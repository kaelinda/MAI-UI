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
 * MAI Grounding Agent - A GUI grounding agent for locating UI elements.
 *
 * This module provides the MAIGroundingAgent class that uses vision-language models
 * to locate UI elements based on natural language instructions.
 */

import OpenAI from "openai";
import PNG from "pngjs";
import {
  MAI_MOBILE_SYS_PROMPT_GROUNDING,
} from "./prompts";
import { pilToBase64, safePilToBytes } from "./utils";

// Constants
const SCALE_FACTOR = 999;

/**
 * Parsed grounding response.
 */
export interface GroundingResult {
  thinking: string | null;
  coordinate: [number, number] | null;
}

/**
 * Runtime configuration for the grounding agent.
 */
export interface GroundingRuntimeConf {
  temperature?: number;
  topK?: number;
  topP?: number;
  maxTokens?: number;
}

/**
 * GUI grounding agent using vision-language models.
 *
 * This agent processes a screenshot and natural language instruction to
 * locate a specific UI element and return its coordinates.
 */
export class MAIGroundingAgent {
  private llmBaseUrl: string;
  private modelName: string;
  private runtimeConf: Required<GroundingRuntimeConf>;
  private client: OpenAI;

  /**
   * Initialize the MAIGroundingAgent.
   */
  constructor(
    llmBaseUrl: string,
    modelName: string,
    runtimeConf?: GroundingRuntimeConf
  ) {
    // Set default configuration
    this.runtimeConf = {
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
   * Get the system prompt for grounding tasks.
   */
  get systemPrompt(): string {
    return MAI_MOBILE_SYS_PROMPT_GROUNDING;
  }

  /**
   * Build the message list for the LLM API call.
   */
  private buildMessages(
    instruction: string,
    image: PNG
  ): OpenAI.Chat.ChatCompletionMessageParam[] {
    const encodedString = pilToBase64(image);

    const messages: OpenAI.Chat.ChatCompletionMessageParam[] = [
      {
        role: "system",
        content: [
          {
            type: "text",
            text: this.systemPrompt,
          },
        ],
      },
      {
        role: "user",
        content: [
          {
            type: "text",
            text: instruction + "\n",
          },
          {
            type: "image_url",
            image_url: {
              url: `data:image/png;base64,${encodedString}`,
            },
          },
        ],
      },
    ];

    return messages;
  }

  /**
   * Predict the coordinate of the UI element based on the instruction.
   */
  async predict(
    instruction: string,
    image: PNG | Uint8Array
  ): Promise<[string, GroundingResult]> {
    // Convert bytes to PNG Image if necessary
    let processedImage: PNG;
    if (image instanceof Uint8Array) {
      const pngjs = require("pngjs");
      processedImage = pngjs.parse(image);
    } else {
      processedImage = image;
    }

    // Ensure RGB mode
    if ((processedImage as any).alpha) {
      const rgbImage = new PNG({ width: processedImage.width, height: processedImage.height });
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

    // Build messages
    const messages = this.buildMessages(instruction, processedImage);

    // Make API call with retry logic
    const maxRetries = 3;
    let prediction: string | null = null;
    let result: GroundingResult | null = null;

    for (let attempt = 0; attempt < maxRetries; attempt++) {
      try {
        const response = await this.client.chat.completions.create({
          model: this.modelName,
          messages: messages,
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
        result = parseGroundingResponse(prediction);
        console.log(`Parsed result:\n${JSON.stringify(result)}`);
        break;
      } catch (e) {
        console.error(`Error on attempt ${attempt + 1}:`, e);
        prediction = null;
        result = null;
      }
    }

    // Return error if all retries failed
    if (prediction === null || result === null) {
      console.log("Max retry attempts reached, returning error flag.");
      return ["llm client error", { thinking: null, coordinate: null }];
    }

    return [prediction, result];
  }
}

/**
 * Parse model output text containing grounding_think and answer tags.
 */
export function parseGroundingResponse(text: string): GroundingResult {
  const trimmedText = text.trim();

  const result: GroundingResult = {
    thinking: null,
    coordinate: null,
  };

  // Extract thinking content
  const thinkMatch = trimmedText.match(/<grounding_think>(.*?)<\/grounding_think>/s);
  if (thinkMatch) {
    result.thinking = thinkMatch[1].trim();
  }

  // Extract answer content
  const answerMatch = trimmedText.match(/<answer>(.*?)<\/answer>/s);
  if (answerMatch) {
    const answerText = answerMatch[1].trim();
    try {
      const answerJson = JSON.parse(answerText);
      const coordinates = answerJson.coordinate as number[];
      if (coordinates.length === 2) {
        // Normalize coordinates from SCALE_FACTOR range to [0, 1]
        const pointX = coordinates[0] / SCALE_FACTOR;
        const pointY = coordinates[1] / SCALE_FACTOR;
        result.coordinate = [pointX, pointY];
      } else {
        throw new Error(
          `Invalid coordinate format: expected 2 values, got ${coordinates.length}`
        );
      }
    } catch (e) {
      throw new Error(`Invalid JSON in answer: ${e}`);
    }
  }

  return result;
}
