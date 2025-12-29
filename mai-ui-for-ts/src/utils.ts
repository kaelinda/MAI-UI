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

/** Utility functions for image processing and conversion. */

import PNG from "pngjs";
import * as fs from "fs";

/**
 * Convert a PNG Image to bytes (PNG format).
 */
export function safePilToBytes(image: PNG | Uint8Array): Uint8Array {
  if (image instanceof Uint8Array) {
    return image;
  } else if (image instanceof PNG) {
    const buffer = PNG.sync.write(image);
    return buffer;
  } else {
    throw new TypeError(
      `Expected PNGjs Image or Uint8Array, got ${typeof image}`
    );
  }
}

/**
 * Convert a PNG Image to base64 encoded string.
 */
export function pilToBase64(image: PNG): string {
  const buffer = PNG.sync.write(image);
  return buffer.toString("base64");
}

/**
 * Save screenshot to file.
 */
export function saveScreenshot(image: PNG, path: string): void {
  const buffer = PNG.sync.write(image);
  fs.writeFileSync(path, buffer);
  console.log(`Screenshot saved in ${path}`);
}

/**
 * Extract click coordinates from action.
 */
export function extractClickCoordinates(
  action: Record<string, unknown>
): [number, number] {
  const coordinate = action.coordinate as [number, number];
  const x = coordinate[0];
  const y = coordinate[1];
  return [x, y];
}

/**
 * Draw points on an image.
 */
export function drawClicksOnImage(
  imagePath: string,
  clickCoords: [number, number],
  outputPath?: string
): PNG {
  const buffer = fs.readFileSync(imagePath);
  const pngjs = require("pngjs");
  const image = pngjs.parse(buffer);

  const [x, y] = clickCoords;
  const radius = 20;

  if (x !== undefined && y !== undefined) {
    // Draw a red circle at the click coordinate
    for (let i = -radius; i <= radius; i++) {
      for (let j = -radius; j <= radius; j++) {
        if (i * i + j * j <= radius * radius) {
          const px = Math.floor(x + i);
          const py = Math.floor(y + j);
          const idx = (py * image.width + px) * 4;
          if (idx >= 0 && idx + 3 < image.data.length) {
            image.data[idx] = 255; // R
            image.data[idx + 1] = 0; // G
            image.data[idx + 2] = 0; // B
            image.data[idx + 3] = 255; // A
          }
        }
      }
    }
  }

  if (outputPath) {
    saveScreenshot(image, outputPath);
  }
  return image;
}

/**
 * Load image from file path or buffer.
 */
export function loadImage(
  source: string | Uint8Array | Buffer
): PNG {
  let buffer: Buffer;

  if (typeof source === "string") {
    buffer = fs.readFileSync(source);
  } else if (source instanceof Uint8Array) {
    buffer = Buffer.from(source);
  } else {
    buffer = source;
  }

  const pngjs = require("pngjs");
  return pngjs.parse(buffer);
}

/**
 * Convert raw pixel data to PNGjs Image.
 */
export function createImageFromData(
  width: number,
  height: number,
  data: Uint8Array
): PNG {
  const image = new PNG({ width, height });
  for (let i = 0; i < data.length && i < image.data.length; i++) {
    image.data[i] = data[i];
  }
  return image;
}
