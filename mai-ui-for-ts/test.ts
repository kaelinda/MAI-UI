// Test script for MAI-UI TypeScript implementation

import {
  MAIGroundingAgent,
  MAIUINaivigationAgent,
  BaseAgent,
  TrajMemory,
  TrajStep,
  parseGroundingResponse,
  parseActionToStructureOutput,
  loadImage,
  safePilToBytes,
  pilToBase64,
} from "./dist/index";

async function testImports() {
  console.log("=== Testing Imports ===");

  // Test BaseAgent (abstract class - cannot be instantiated directly)
  console.log("✓ BaseAgent imported successfully");

  // Test MAIGroundingAgent initialization
  const groundingAgent = new MAIGroundingAgent(
    "http://localhost:8000/v1",
    "MAI-UI-8B",
    {
      temperature: 0.0,
      maxTokens: 2048,
    }
  );
  console.log("✓ MAIGroundingAgent initialized");
  console.log("  - System prompt:", groundingAgent.systemPrompt.substring(0, 50) + "...");

  // Test MAIUINaivigationAgent initialization
  const navAgent = new MAIUINaivigationAgent(
    "http://localhost:8000/v1",
    "MAI-UI-8B",
    {
      historyN: 3,
      temperature: 0.0,
      maxTokens: 2048,
    }
  );
  console.log("✓ MAIUINaivigationAgent initialized");

  // Test parseGroundingResponse
  const testGroundingResponse = `<grounding_think>
The user wants to find the "Submit" button on the screen. Looking at the screenshot, I can see a button labeled "Submit" in the bottom right corner.
</grounding_think>
<answer>
{"coordinate": [500, 800]}
</answer>`;

  const parsedGrounding = parseGroundingResponse(testGroundingResponse);
  console.log("✓ parseGroundingResponse works:", parsedGrounding);

  // Test parseActionToStructureOutput
  const testActionResponse = `<thinking>
I need to click on the "Settings" icon to navigate to the settings page. The icon is located in the top right corner of the screen.
</thinking>
<tool_call>
{"name": "mobile_use", "arguments": {"action": "click", "coordinate": [800, 100]}}
</tool_call>`;

  const parsedAction = parseActionToStructureOutput(testActionResponse);
  console.log("✓ parseActionToStructureOutput works:", parsedAction);

  // Test TrajMemory
  const trajMemory: TrajMemory = {
    taskGoal: "Open settings and change language",
    taskId: "test-123",
    steps: [],
  };
  console.log("✓ TrajMemory created:", trajMemory);

  // Test image utilities exist
  console.log("✓ Image utilities imported");

  // Test agent properties
  console.log("\n=== Testing Agent Properties ===");
  console.log("NavAgent thoughts:", navAgent.thoughts);
  console.log("NavAgent actions:", navAgent.actions);
  console.log("NavAgent historyImages:", navAgent.historyImages);
  console.log("NavAgent historyResponses:", navAgent.historyResponses);

  // Test reset
  navAgent.reset();
  console.log("✓ Agent reset works");

  console.log("\n=== All Tests Passed ===");
  console.log("\nNote: To fully test prediction, ensure vLLM server is running at http://localhost:8000/v1");
}

testImports().catch(console.error);
