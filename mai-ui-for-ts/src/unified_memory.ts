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

/** Unified memory structures for trajectory tracking. */

import PNG from "pngjs";

/**
 * Represents a single step in an agent's trajectory.
 */
export interface TrajStep {
  /** PNG Image of the screen at this step. */
  screenshot: PNG;
  /** Accessibility tree data for the screen. */
  accessibilityTree: Record<string, unknown> | null;
  /** Raw model prediction/response. */
  prediction: string;
  /** Parsed action dictionary. */
  action: Record<string, unknown>;
  /** Conclusion or summary of the step. */
  conclusion: string;
  /** Model's reasoning/thinking process. */
  thought: string;
  /** Index of this step in the trajectory. */
  stepIndex: number;
  /** Type of agent that produced this step. */
  agentType: string;
  /** Name of the model used. */
  modelName: string;
  /** Original screenshot as bytes (for compatibility). */
  screenshotBytes?: Uint8Array;
  /** Structured action with metadata. */
  structuredAction?: Record<string, unknown>;
}

/**
 * Container for a complete trajectory of agent steps.
 */
export interface TrajMemory {
  /** The goal/instruction for this trajectory. */
  taskGoal: string;
  /** Unique identifier for the task. */
  taskId: string;
  /** List of trajectory steps. */
  steps: TrajStep[];
}

/**
 * Default factory for creating an empty steps array.
 */
export function createEmptySteps(): TrajStep[] {
  return [];
}
