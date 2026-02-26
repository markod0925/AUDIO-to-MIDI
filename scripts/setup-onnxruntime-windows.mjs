#!/usr/bin/env node
import { spawnSync } from 'node:child_process';
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import process from 'node:process';
import { pipeline } from 'node:stream/promises';

const PROJECT_ROOT = path.resolve(path.dirname(new URL(import.meta.url).pathname), '..');
const ONNXRUNTIME_ROOT = path.join(PROJECT_ROOT, 'third_party', 'onnxruntime');
const TARGET_DIR = path.join(ONNXRUNTIME_ROOT, 'windows-x64');
const DEFAULT_VERSION = '1.14.1';

function normalizeText(value) {
  return String(value || '').trim();
}

function usage() {
  return [
    'Usage: node scripts/setup-onnxruntime-windows.mjs [--version <semver>] [--force]',
    '',
    'Downloads ONNX Runtime Windows x64 package from GitHub releases and installs it into:',
    '  third_party/onnxruntime/windows-x64',
    '',
    'Options:',
    '  --version <semver>  ONNX Runtime version (default: 1.14.1)',
    '  --force             Remove existing windows-x64 directory before install',
    '  --help              Show this message'
  ].join('\n');
}

function parseArgs(argv) {
  const args = {
    version: DEFAULT_VERSION,
    force: false,
    help: false
  };

  for (let i = 0; i < argv.length; i += 1) {
    const token = argv[i];
    const next = argv[i + 1];

    if (token === '--version' && next) {
      args.version = normalizeText(next) || DEFAULT_VERSION;
      i += 1;
      continue;
    }
    if (token === '--force') {
      args.force = true;
      continue;
    }
    if (token === '--help' || token === '-h') {
      args.help = true;
      continue;
    }

    throw new Error(`Unknown argument: ${token}`);
  }

  return args;
}

function buildDownloadUrl(version) {
  return `https://github.com/microsoft/onnxruntime/releases/download/v${version}/onnxruntime-win-x64-${version}.zip`;
}

async function downloadArchive(url, destination) {
  const response = await fetch(url);
  if (!response.ok || !response.body) {
    throw new Error(`Download failed (${response.status}): ${url}`);
  }

  const output = await fs.open(destination, 'w');
  try {
    await pipeline(response.body, output.createWriteStream());
  } finally {
    await output.close();
  }
}

function runCommand(command, args) {
  const result = spawnSync(command, args, {
    cwd: PROJECT_ROOT,
    stdio: 'pipe',
    env: process.env
  });
  return result;
}

function commandSucceeded(result) {
  return result && !result.error && result.status === 0;
}

function formatCommandFailure(result) {
  if (!result) return 'unknown failure';
  if (result.error?.message) return result.error.message;
  const stderr = String(result.stderr || '').trim();
  if (stderr) return stderr;
  return `exit code ${String(result.status)}`;
}

function extractArchive(archivePath, destinationDir) {
  const unzipResult = runCommand('unzip', ['-q', archivePath, '-d', destinationDir]);
  if (commandSucceeded(unzipResult)) return;

  const tarResult = runCommand('tar', ['-xf', archivePath, '-C', destinationDir]);
  if (commandSucceeded(tarResult)) return;

  const pythonResult = runCommand('python3', ['-m', 'zipfile', '-e', archivePath, destinationDir]);
  if (commandSucceeded(pythonResult)) return;

  if (process.platform === 'win32') {
    const psScript = [
      '$ErrorActionPreference = "Stop";',
      `Expand-Archive -Path '${archivePath.replace(/'/g, "''")}' -DestinationPath '${destinationDir.replace(/'/g, "''")}' -Force;`
    ].join(' ');
    const psResult = runCommand('powershell', ['-NoProfile', '-Command', psScript]);
    if (commandSucceeded(psResult)) return;

    throw new Error(`Failed to extract archive with PowerShell: ${formatCommandFailure(psResult)}`);
  }

  throw new Error(
    `Failed to extract archive. Tried unzip (${formatCommandFailure(unzipResult)}), tar (${formatCommandFailure(
      tarResult
    )}), python3 -m zipfile (${formatCommandFailure(pythonResult)}).`
  );
}

async function resolveExtractedRoot(tempDir, version) {
  const candidates = await fs.readdir(tempDir, { withFileTypes: true });
  const expectedPrefix = `onnxruntime-win-x64-${version}`;
  for (const candidate of candidates) {
    if (!candidate.isDirectory()) continue;
    if (candidate.name === expectedPrefix) {
      return path.join(tempDir, candidate.name);
    }
  }

  const dirs = candidates.filter((entry) => entry.isDirectory()).map((entry) => entry.name);
  throw new Error(`Could not find extracted directory "${expectedPrefix}" inside ${tempDir}. Found: ${dirs.join(', ') || '(none)'}`);
}

async function ensureRequiredFiles(rootDir) {
  const includeDir = path.join(rootDir, 'include');
  const libDir = path.join(rootDir, 'lib');
  const requiredFiles = [
    path.join(includeDir, 'onnxruntime_c_api.h'),
    path.join(includeDir, 'onnxruntime_cxx_api.h'),
    path.join(libDir, 'onnxruntime.dll'),
    path.join(libDir, 'onnxruntime.lib')
  ];

  await fs.access(includeDir);
  await fs.access(libDir);
  await Promise.all(requiredFiles.map((filePath) => fs.access(filePath)));
}

async function copyRuntimeTree(sourceRoot, targetRoot, force) {
  if (force) {
    await fs.rm(targetRoot, { recursive: true, force: true });
  }

  await fs.mkdir(targetRoot, { recursive: true });
  await fs.cp(path.join(sourceRoot, 'include'), path.join(targetRoot, 'include'), { recursive: true, force: true });
  await fs.cp(path.join(sourceRoot, 'lib'), path.join(targetRoot, 'lib'), { recursive: true, force: true });
}

async function validateTargetLayout(targetRoot) {
  const requiredFiles = [
    path.join(targetRoot, 'include', 'onnxruntime_c_api.h'),
    path.join(targetRoot, 'include', 'onnxruntime_cxx_api.h'),
    path.join(targetRoot, 'lib', 'onnxruntime.dll'),
    path.join(targetRoot, 'lib', 'onnxruntime.lib')
  ];
  await Promise.all(requiredFiles.map((filePath) => fs.access(filePath)));
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  if (args.help) {
    process.stdout.write(`${usage()}\n`);
    return;
  }

  const version = normalizeText(args.version) || DEFAULT_VERSION;
  const url = buildDownloadUrl(version);
  const tempDir = await fs.mkdtemp(path.join(os.tmpdir(), `onnxruntime-win-x64-${version}-`));
  const archivePath = path.join(tempDir, `onnxruntime-win-x64-${version}.zip`);

  process.stdout.write(`Downloading ONNX Runtime ${version}...\n`);
  process.stdout.write(`URL: ${url}\n`);

  try {
    await downloadArchive(url, archivePath);
    process.stdout.write('Extracting archive...\n');
    extractArchive(archivePath, tempDir);

    const extractedRoot = await resolveExtractedRoot(tempDir, version);
    await ensureRequiredFiles(extractedRoot);
    await copyRuntimeTree(extractedRoot, TARGET_DIR, args.force);
    await validateTargetLayout(TARGET_DIR);

    process.stdout.write(`Installed ONNX Runtime windows-x64 to ${TARGET_DIR}\n`);
    process.stdout.write('Validated files: include/onnxruntime_c_api.h, include/onnxruntime_cxx_api.h, lib/onnxruntime.dll, lib/onnxruntime.lib\n');
  } finally {
    await fs.rm(tempDir, { recursive: true, force: true }).catch(() => undefined);
  }
}

main().catch((error) => {
  const message = error instanceof Error ? error.message : String(error);
  process.stderr.write(`Error: ${message}\n`);
  process.exit(1);
});
