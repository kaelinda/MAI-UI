// Copyright (c) 2025, Alibaba Cloud and its affiliates;
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//    http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

/**
 * MAI Mobile Agent - A GUI automation agent for mobile devices.
 *
 * This module provides the MAIMobileAgent class that uses vision-language models
 * to interact with mobile device interfaces based on natural language instructions.
 */

import OpenAI from "openai";
import PNG from "pngjs";
import { BaseAgent } from "./base";
import {
  MAI_MOBILE_SYS_PROMPT,
  MAI_MOBILE_SYS_PROMPT_ASK_USER_MCP_TEMPLATE,
} from "./prompts";
import { pilToBase64, safePilToBytes } from "./utils";
import { TrajStep, TrajMemory } from "./unified_memory";

// Constants
const SCALE_FACTOR = 999;

/**
 * MCP tool definition.
 */
export interface MCPTool {
  name: string;
  description: string;
  parameters: Record<string, unknown>;
}

/**
 * Runtime configuration for the navigation agent.
 */
export interface NavigationRuntimeConf {
  historyN?: number;
  temperature?: number;
  topK?: number;
  topP?: number;
  maxTokens?: number;
}

/**
 * Mask image URLs in messages for logging purposes.
 */
function maskImageUrlsForLogging(
  messages: OpenAI.Chat.ChatCompletionMessageParam[]
): OpenAI.Chat.ChatCompletionMessageParam[] {
  const messagesMasked = JSON.parse(JSON.stringify(messages));

  for (const message of messagesMasked) {
    const content = message.content;
    if (Array.isArray(content)) {
      for (const item of content) {
        if (
          typeof item === "object" &&
          item !== null &&
          "image_url" in item
        ) {
          (item as { image_url: { url: string } }).image_url.url =
            "[IMAGE_DATA]";
        }
      }
    }
  }

  return messagesMasked;
}

/**
 * Parse text containing XML-style tags to extract thinking and tool_call content.
 */
interface TaggedTextResult {
  thinking: string | null;
  toolCall: string | null;
}

function parseTaggedText(text: string): TaggedTextResult {
  let processedText = text;

  // Handle thinking model output format
  if (text.includes("</thinking>\n\n") && !text.includes("</thinking>")) {
    processedText = text.replace(
      /<\/thinking>\n\n/g,
      "</thinking>"
    );
    processedText = "<thinking>" + processedText;
  }

  // Define regex pattern with non-greedy matching
  const pattern =
    /<thinking>(.*?)<\/thinking>.*?<tool_call>(.*?)<\/tool_call>/s;

  const result: TaggedTextResult = {
    thinking: null,
    toolCall: null,
  };

  const match = processedText.match(pattern);
  if (match) {
    result.thinking = match[1].trim().replace(/^"|"$/g, "");
    result.toolCall = match[2].trim().replace(/^"|"$/g, "");
  }

  // Parse tool_call as JSON
  if (result.toolCall) {
    try {
      result.toolCall = JSON.parse(result.toolCall);
    } catch (e) {
      throw new Error(`Invalid JSON in tool_call: ${e}`);
    }
  }

  return result;
}

/**
 * Parse model output text into structured action format.
 */
interface ActionParseResult {
  thinking: string | null;
  actionJson: Record<string, unknown>;
}

export function parseActionToStructureOutput(text: string): ActionParseResult {
  const trimmedText = text.trim();

  const results = parseTaggedText(trimmedText);
  const thinking = results.thinking;
  const toolCall = results.toolCall as unknown as Record<string, unknown> | null;
  const action = (toolCall?.arguments as Record<string, unknown>) || {};

  // Normalize coordinates from SCALE_FACTOR range to [0, 1]
  if ("coordinate" in action) {
    const coordinates = action.coordinate as number[];
    if (coordinates.length === 2) {
      const pointX = coordinates[0] / SCALE_FACTOR;
      const pointY = coordinates[1] / SCALE_FACTOR;
      action.coordinate = [pointX, pointY];
    } else if (coordinates.length === 4) {
      const x1 = coordinates[0];
      const y1 = coordinates[1];
      const x2 = coordinates[2];
      const y2 = coordinates[3];
      const pointX = (x1 + x2) / 2 / SCALE_FACTOR;
      const pointY = (y1 + y2) / 2 / SCALE_FACTOR;
      action.coordinate = [pointX, pointY];
    } else {
      throw new Error(
        `Invalid coordinate format: expected 2 or 4 values, got ${coordinates.length}`
      );
    }
  }

  return {
    thinking,
    actionJson: action,
  };
}

/**
 * Mobile automation agent using vision-language models.
 */
export class MAIUINaivigationAgent extends BaseAgent {
  private llmBaseUrl: string;
  private modelName: string;
  private runtimeConf: Required<NavigationRuntimeConf>;
  private client: OpenAI;
  private tools: MCPTool[];

  constructor(
    llmBaseUrl: string,
    modelName: string,
    runtimeConf?: NavigationRuntimeConf,
    tools?: MCPTool[]
  ) {
    super();

    // Store MCP tools
    this.tools = tools || [];

    // Set default configuration
    this.runtimeConf = {
      historyN: runtimeConf?.historyN ?? 3,
      temperature: runtimeConf?.temperature ?? 0.0,
      topK: runtimeConf?.topK ?? -1,
      topP: runtimeConf?.topP ?? 1.0,
      maxTokens: runtimeConf?.maxTokens ?? 2048,
    };

    this.llmBaseUrl = llmBaseUrl;
    this.modelName = modelName;
    this.client = new OpenAI({
      baseURL: this.llmBaseUrl,
      apiKey: "empty",
    });
  }

  /**
   * Generate the system prompt based on available MCP tools.
   */
  get systemPrompt(): string {
    if (this.tools.length > 0) {
      const toolsStr = this.tools
        .map((tool) => JSON.stringify(tool, null, 0))
        .join("\n");
      return MAI_MOBILE_SYS_PROMPT_ASK_USER_MCP_TEMPLATE({ tools: toolsStr });
    }
    return MAI_MOBILE_SYS_PROMPT;
  }

  /**
   * Generate formatted history responses for context.
   */
  get historyResponses(): string[] {
    const historyResponses: string[] = [];

    for (const step of this.trajMemory.steps) {
      const thinking = step.thought;
      const structuredAction = step.structuredAction;

      if (!structuredAction) {
        continue;
      }

      const actionJson = { ...(structuredAction.actionJson as Record<string, unknown>) };

      // Convert normalized coordinates back to SCALE_FACTOR range
      if ("coordinate" in actionJson) {
        const coordinates = actionJson.coordinate as number[];
        if (coordinates.length === 2) {
          const pointX = coordinates[0];
          const pointY = coordinates[1];
          actionJson.coordinate = [
            Math.round(pointX * SCALE_FACTOR),
            Math.round(pointY * SCALE_FACTOR),
          ];
        } else if (coordinates.length === 4) {
          // Should not happen in this direction
          continue;
        }
      }

      const toolCallDict = {
        name: "mobile_use",
        arguments: actionJson,
      };
      const toolCallJson = JSON.stringify(toolCallDict, [",", ":"]);
      historyResponses.push(
        `<thinking>\n${thinking}\n</thinking>\n<tool_call>\n${toolCallJson}\n</tool_call>`
      );
    }

    return historyResponses;
  }

  /**
   * Prepare image list including history and current screenshot.
   */
  private prepareImages(screenshotBytes: Uint8Array): PNG[] {
    let recentHistory: (Uint8Array | PNG)[] = [];

    // Calculate how many history images to include
    if (this.historyImages.length > 0) {
      const maxHistory = Math.min(
        this.historyImages.length,
        this.runtimeConf.historyN - 1
      );
      const historySlice = this.historyImages.slice(-maxHistory);
      recentHistory = [...historySlice];
    }

    // Add current image bytes
    recentHistory.push(screenshotBytes);

    // Normalize input type and convert to PNG format
    const images: PNG[] = [];
    for (const image of recentHistory) {
      let processedImage: PNG;

      if (image instanceof Uint8Array) {
        const pngjs = require("pngjs");
        processedImage = pngjs.parse(image);
      } else if (image instanceof PNG) {
        processedImage = image;
      } else {
        throw new TypeError(`Unidentified images type: ${typeof image}`);
      }

      // Ensure RGB mode
      if ((processedImage as any).alpha) {
        const rgbImage = new PNG({
          width: processedImage.width,
          height: processedImage.height,
        });
        for (let y = 0; y < processedImage.height; y++) {
          for (let x = 0; x < processedImage.width; x++) {
            const srcIdx = (y * processedImage.width + x) * 4;
            const dstIdx = (y * rgbImage.width + x) * 3;
            rgbImage.data[dstIdx] = processedImage.data[srcIdx];
            rgbImage.data[dstIdx + 1] = processedImage.data[srcIdx + 1];
            rgbImage.data[dstIdx + 2] = processedImage.data[srcIdx + 2];
          }
        }
        processedImage = rgbImage;
      }

      images.push(processedImage);
    }

    return images;
  }

  /**
   * Build the message list for the LLM API call.
   */
  private buildMessages(
    instruction: string,
    images: PNG[]
  ): OpenAI.Chat.ChatCompletionMessageParam[] {
    const messages: OpenAI.Chat.ChatCompletionMessageParam[] = [
      {
        role: "system",
        content: [{ type: "text", text: this.systemPrompt }],
      },
      {
        role: "user",
        content: [{ type: "text", text: instruction }],
      },
    ];

    const historyResponses = this.historyResponses;
    let imageNum = 0;

    if (historyResponses.length > 0) {
      for (
        let historyIdx = 0;
        historyIdx < historyResponses.length;
        historyIdx++
      ) {
        // Only include images for recent history
        if (
          historyIdx + this.runtimeConf.historyN >=
          historyResponses.length
        ) {
          // Add image before the assistant response
          if (imageNum < images.length - 1) {
            const curImage = images[imageNum];
            const encodedString = pilToBase64(curImage);
            messages.push({
              role: "user",
              content: [
                {
                  type: "image_url",
                  image_url: {
                    url: `data:image/png;base64,${encodedString}`,
                  },
                },
              ],
            });
            imageNum++;
          }
        }

        messages.push({
          role: "assistant",
          content: [{ type: "text", text: historyResponses[historyIdx] }],
        });
      }

      // Add current image (last one in images list)
      if (imageNum < images.length) {
        const curImage = images[imageNum];
        const encodedString = pilToBase64(curImage);
        messages.push({
          role: "user",
          content: [
            {
              type: "image_url",
              image_url: {
                url: `data:image/png;base64,${encodedString}`,
              },
            },
          ],
        });
      }
    } else {
      // No history, just add the current image
      const curImage = images[0];
      const encodedString = pilToBase64(curImage);
      messages.push({
        role: "user",
        content: [
          {
            type: "image_url",
            image_url: {
              url: `data:image/png;base64,${encodedString}`,
            },
          },
        ],
      });
    }

    return messages;
  }

  /**
   * Predict the next action based on the current observation.
   */
  async predict(
    instruction: string,
    obs: {
      screenshot: PNG | Uint8Array;
      accessibilityTree?: Record<string, unknown>;
    },
    ..._kwargs: unknown[]
  ): Promise<[string, Record<string, unknown>]> {
    // Set task goal if not already set
    if (!this.trajMemory.taskGoal) {
      this.trajMemory.taskGoal = instruction;
    }

    // Process screenshot
    let screenshotImage: PNG;
    if (obs.screenshot instanceof Uint8Array) {
      const pngjs = require("pngjs");
      screenshotImage = pngjs.parse(obs.screenshot);
    } else {
      screenshotImage = obs.screenshot;
    }
    const screenshotBytes = safePilToBytes(screenshotImage);

    // Prepare images
    const images = this.prepareImages(screenshotBytes);

    // Build messages
    const messages = this.buildMessages(instruction, images);

    // Make API call with retry logic
    const maxRetries = 3;
    let prediction: string | null = null;
    let actionJson: Record<string, unknown> | null = null;
    let thinking: string = "";

    for (let attempt = 0; attempt < maxRetries; attempt++) {
      try {
        const messagesPrint = maskImageUrlsForLogging(messages);
        console.log(
          `Messages (attempt ${attempt + 1}):\n${JSON.stringify(
            messagesPrint,
            null,
            2
          )}`
        );

        const response = await this.client.chat.completions.create({
          model: this.modelName,
          messages: messages as OpenAI.Chat.ChatCompletionUserMessageParam[],
          max_tokens: this.runtimeConf.maxTokens,
          temperature: this.runtimeConf.temperature,
          top_p: this.runtimeConf.topP,
          frequency_penalty: 0.0,
          presence_penalty: 0.0,
          seed: 42,
        } as any);

        prediction = response.choices[0]?.message?.content?.trim() || "";
        console.log(`Raw response:\n${prediction}`);

        // Parse response
        const parsedResponse = parseActionToStructureOutput(prediction);
        const thinking = parsedResponse.thinking;
        actionJson = parsedResponse.actionJson;
        console.log(`Parsed response:\n${JSON.stringify(parsedResponse)}`);
        break;
      } catch (e) {
        console.error(`Error on attempt ${attempt + 1}:`, e);
        prediction = null;
        actionJson = null;
      }
    }

    // Return error if all retries failed
    if (prediction === null || actionJson === null) {
      console.log("Max retry attempts reached, returning error flag.");
      return ["llm client error", { action: null }];
    }

    // Create and store trajectory step
    const trajStep: TrajStep = {
      screenshot: screenshotImage,
      accessibilityTree: obs.accessibilityTree || null,
      prediction: prediction,
      action: actionJson,
      conclusion: "",
      thought: thinking || "",
      stepIndex: this.trajMemory.steps.length,
      agentType: "MAIMobileAgent",
      modelName: this.modelName,
      screenshotBytes: screenshotBytes,
      structuredAction: { actionJson },
    };
    this.trajMemory.steps.push(trajStep);

    return [prediction, actionJson];
  }

  /**
   * Reset the trajectory memory for a new task.
   */
  reset(): void {
    super.reset();
  }
}
