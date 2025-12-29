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

/** Base agent class for mobile GUI automation agents. */

import PNG from "pngjs";
import {
  TrajMemory,
  TrajStep,
  createEmptySteps,
} from "./unified_memory";

/**
 * Abstract base class for all GUI automation agents.
 * Provides common functionality for trajectory management
 * and defines the interface that all agents must implement.
 */
export abstract class BaseAgent {
  protected trajMemory: TrajMemory;

  constructor() {
    this.trajMemory = {
      taskGoal: "",
      taskId: "",
      steps: [],
    };
  }

  /**
   * Get the list of thoughts from trajectory memory.
   */
  get thoughts(): string[] {
    return this.trajMemory.steps.map((step) => step.thought || "");
  }

  /**
   * Get the list of actions from trajectory memory.
   */
  get actions(): Record<string, unknown>[] {
    return this.trajMemory.steps.map((step) => step.action);
  }

  /**
   * Get the list of conclusions from trajectory memory.
   */
  get conclusions(): string[] {
    return this.trajMemory.steps.map((step) => step.conclusion);
  }

  /**
   * Get the list of observations from trajectory memory.
   */
  get observations(): Array<{
    screenshot: Uint8Array | undefined;
    accessibilityTree: Record<string, unknown> | null;
  }> {
    return this.trajMemory.steps.map((step) => ({
      screenshot: step.screenshotBytes,
      accessibilityTree: step.accessibilityTree,
    }));
  }

  /**
   * Get the list of screenshot bytes from trajectory memory.
   */
  get historyImages(): Uint8Array[] {
    return this.trajMemory.steps.map((step) => step.screenshotBytes as Uint8Array);
  }

  /**
   * Get the list of predictions from trajectory memory.
   */
  get historyResponses(): string[] {
    return this.trajMemory.steps.map((step) => step.prediction);
  }

  /**
   * Predict the next action based on the current observation.
   * Must be implemented by subclasses.
   */
  abstract predict(
    instruction: string,
    obs: {
      screenshot: PNG | Uint8Array;
      accessibilityTree?: Record<string, unknown>;
    },
    ...kwargs: unknown[]
  ): Promise<[string, Record<string, unknown>]>;

  /**
   * Reset the trajectory memory for a new task.
   */
  reset(): void {
    this.trajMemory = {
      taskGoal: "",
      taskId: "",
      steps: [],
    };
  }

  /**
   * Load trajectory from existing TrajMemory object.
   */
  loadTraj(trajMemory: TrajMemory): void {
    this.trajMemory = trajMemory;
  }

  /**
   * Save current trajectory to a serializable format.
   */
  saveTraj(): Record<string, unknown> {
    const stepsData = this.trajMemory.steps.map((step) => ({
      screenshotBytes: step.screenshotBytes,
      accessibilityTree: step.accessibilityTree,
      prediction: step.prediction,
      action: step.action,
      conclusion: step.conclusion,
      thought: step.thought,
      stepIndex: step.stepIndex,
      agentType: step.agentType,
      modelName: step.modelName,
    }));

    return {
      taskGoal: this.trajMemory.taskGoal,
      taskId: this.trajMemory.taskId,
      steps: stepsData,
    };
  }
}
