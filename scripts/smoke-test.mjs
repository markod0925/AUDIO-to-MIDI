#!/usr/bin/env node
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { createAudioToMidiConverter as createLegacyConverter } from '../src/index.mjs';

async function main() {
  const fixture = process.argv[2] ? path.resolve(process.argv[2]) : '';
  if (!fixture) {
    process.stdout.write('Smoke test skipped: provide an audio fixture path as argv[2].\n');
    return;
  }

  const source = await fs.readFile(fixture);
  const converter = createLegacyConverter({
    modelDir: path.resolve(process.cwd(), 'assets/models/basic-pitch'),
    modelDirLabel: 'assets/models/basic-pitch'
  });
  const midi = await converter.convertAudioBufferToMidiBuffer(source, path.extname(fixture), {
    conversionPreset: 'balanced'
  });
  const outPath = path.join(os.tmpdir(), 'audio-midi-smoke.mid');
  await fs.writeFile(outPath, midi);
  process.stdout.write(`Smoke test output: ${outPath}\n`);
}

main().catch((error) => {
  process.stderr.write(`${error instanceof Error ? error.message : String(error)}\n`);
  process.exitCode = 1;
});
