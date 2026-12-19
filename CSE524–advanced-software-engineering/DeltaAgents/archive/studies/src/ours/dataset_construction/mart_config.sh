#!/usr/bin/env bash
set -euo pipefail
ours=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)
[[ $# = 1 ]]
target=$(realpath -m -- "$1")
[[ $target = "$ours/"* && ! -e $target ]]
config="$ours/lib/mart-runtime/home/MART/build/tools/useful/mconf-scope/default_allmax.mconf"
profile=${MART_PROFILE:-compatible}
[[ $profile = compatible || $profile = pilot || $profile = comparisons-constants || $profile = compact-pilot ]]
# Whole-statement deletion/trapping can dispatch to MART's struct-return matcher.
awk -v profile="$profile" '
    !index($0, "-->") {print; next}
    {
        split_at = index($0, "-->")
        lhs = substr($0, 1, split_at + 2)
        n = split(substr($0, split_at + 3), rules, ";")
        output = ""
        for (i = 1; i <= n; i++) {
            if (rules[i] !~ /^[[:space:]]*$/ && rules[i] !~ /,[[:space:]]*(DELSTMT|TRAPSTMT)[[:space:]]*$/ \
                && (profile == "compatible" || rules[i] ~ /,[[:space:]]*(CONSTVAL|EQ|NEQ)\(/ \
                    || (profile != "compact-pilot" && rules[i] ~ /,[[:space:]]*(LT|LE|GT|GE)\(/) \
                    || (profile == "pilot" && rules[i] ~ /,[[:space:]]*OPERAND\(/)))
                output = output rules[i] ";"
        }
        if (output != "") print lhs output
    }
' "$config" > "$target"
