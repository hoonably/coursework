# Experiment dependencies

| Path | Contents |
|---|---|
| `mart` | Upstream MART source and documentation |
| `mart-image` | Digest-verified image layers for `thierrytct/mart:llvm-11` |
| `mart-runtime` | LLVM 11 and official MART tools extracted from the image |
| `gnulib` | Headers pinned to the historical Coreutils revisions |
| `compat/glibc` | Header compatibility for compiling historical C with the selected runtime |
| `model-tools` | Local Windows dependencies for XGBoost and evaluation |
| `pdf-tools` | Local PDF text extraction dependency |

`runtime_exec.sh` starts the downloaded tools in the WSL rootless runtime. It reads only the case working directory and explicit build dependencies, and runs with a fresh network namespace. The scoped dataset scripts measure and limit the tool process tree.
