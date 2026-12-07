# Code coverage

Scalars measures line and function coverage of its own sources, `include/` and
`src/`, while its C++ test suite runs. The report is produced by
[coverage-tool](https://github.com/KhwarizmiAnalytix/coverage-tool), called
from `Scripts/setup.py`. The coverage code in `setup.py` is the same in every
KhwarizmiAnalytix repository; what is specific to Scalars lives in
[`coverage.toml`](../coverage.toml).

## Run it

```sh
pip install -U coverage-tool    # 2026.12.7.1 or later
cd Scripts
python3 setup.py config.build.test.coverage
```

`coverage` combines with the other tokens, for example
`python3 setup.py config.build.test.clangtidy.cppcheck.coverage`. It turns on
`SCALARS_ENABLE_COVERAGE` and testing, builds a Debug tree named
`build_ninja_..._coverage_debug`, runs the tests and writes the report.

Install or upgrade coverage-tool with the same `python3` that runs
`setup.py`. With conda, that is the active environment's Python, not the
system one. Check with:

```sh
python3 -c "import coverage_tool; print(coverage_tool.__version__)"
```

## Read the report

Everything is under `<build directory>/coverage_report/`:

| File | Content |
| --- | --- |
| `html/index.html` | Totals, then one page per folder (`include/…`, `src/…`) and per file, with each line marked covered or not |
| `coverage_summary.json` | Line and function totals, per file and overall, for scripts and CI |
| `coverage.lcov` (Clang) or `../coverage_filtered.info` (GCC) | The LCOV data the report was built from |

`setup.py` also prints the overall line and function coverage at the end of
the run.

## How it works

`setup.py` calls `coverage_tool.get_coverage(compiler="auto", ...)` with the
build directory and the repository root. The compiler is read from
`CMakeCache.txt`. With `SCALARS_ENABLE_COVERAGE` on, CMake instruments the
build for that compiler:

| Compiler | Instrumentation | Collection |
| --- | --- | --- |
| Clang | `-fprofile-instr-generate -fcoverage-mapping` | Each test executable whose CTest label is one of the `modules` in `coverage.toml` runs once; `llvm-profdata` merges the profiles and `llvm-cov` exports them |
| GCC | `--coverage` | `lcov` captures the `.gcda` files, keeps files under the repository root, then drops the exclusions |
| MSVC | PDBs (`/Zi /DEBUG`) | OpenCppCoverage runs each test executable found under the build directory (`[coverage.tests] patterns`) |

Static and shared builds both work. With Clang, each module's shared
library (`lib<module>.dylib`, `.so` or `.dll`) is passed to `llvm-cov` when
it exists; in a static build, the instrumented code is inside the test
executables. Prefer the default shared build for coverage: a static link
leaves out source files no test calls, so they are missing from the report
instead of showing as uncovered, and the percentage comes out higher.

Files under the build directory, such as googletest fetched into `_deps/`,
are never part of the report.

Bazel builds, where `Scripts/setup_bazel.py` supports them, produce their own
LCOV through `bazel coverage`; this page covers the CMake build.

## Configure it

`coverage.toml`, at the repository root, holds the settings for Scalars:

| Key | Meaning |
| --- | --- |
| `[coverage] modules` | Module names; tests are matched to a module by CTest label first |
| `[coverage] min_coverage` | Optional line-coverage gate: the run fails below it |
| `[coverage.exclude] patterns` | Files to drop from GCC reports (`lcov --remove` globs) |
| `[coverage.exclude] llvm_ignore_regex` | Files to drop from Clang reports (`llvm-cov` regexes) |
| `[coverage.gcc] lcov_ignore_errors` | lcov error classes to treat as warnings |
| `[coverage.tests]` | Test executable naming, used only when CTest metadata is missing |

Change behavior here, not in `setup.py`, so the script stays identical
across repositories.

## Troubleshooting

- **The HTML report lists every file in one flat page.** The `python3` that
  ran `setup.py` has coverage-tool older than 2026.12.7. Upgrade it in that
  environment, delete `coverage_report/html`, and run again.
- **"No profraw generated"** The tests were built without instrumentation.
  Rerun with the `config` token so CMake reconfigures with coverage on.
- **"Test executable not found"** No CTest test is labelled or named after a
  module in `coverage.toml`, and no executable matches `[coverage.tests]`.
  In the build directory, `ctest -N -L <module>` lists the tests labelled
  with a module.
- **lcov stops on "inconsistent", "format" or similar.** Add that class to
  `lcov_ignore_errors`.

## Baseline

Measured on 2026-12-07 with `python3 setup.py config.build.test.coverage` (macOS arm64, Debug, shared libraries, Clang 22.1.2):

| | Covered | Total | Percent |
| --- | ---: | ---: | ---: |
| Lines | 4104 | 4136 | 99.23% |
| Functions | 811 | 819 | 99.02% |

Run the command again to see the current figures.
