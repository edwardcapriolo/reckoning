#!/usr/bin/env sh
set -eu

# Resolve JDK installations on the current host and print a Maven toolchains file.
# The output is temporary because absolute JDK paths are machine-specific.

find_jdk() {
    version=$1

    if [ "${JAVA_HOME:-}" != "" ] && [ -x "$JAVA_HOME/bin/javac" ]; then
        case "$($JAVA_HOME/bin/java -version 2>&1)" in
            *"\"$version."*) printf '%s' "$JAVA_HOME"; return 0 ;;
        esac
    fi

    if [ -x /usr/libexec/java_home ]; then
        candidate=$(/usr/libexec/java_home -v "$version" 2>/dev/null || true)
        if [ -n "$candidate" ] && [ -x "$candidate/bin/javac" ]; then
            printf '%s' "$candidate"
            return 0
        fi
    fi

    if command -v brew >/dev/null 2>&1; then
        for formula in "openjdk@$version" "openjdk"; do
            candidate=$(brew --prefix "$formula" 2>/dev/null || true)
            if [ -x "$candidate/bin/javac" ]; then
                case "$($candidate/bin/java -version 2>&1)" in
                    *"\"$version."*)
                        printf '%s' "$candidate"
                        return 0
                        ;;
                esac
            fi
        done
    fi

    for candidate in \
        "/usr/lib/jvm/java-$version-openjdk" \
        "/usr/lib/jvm/java-$version-openjdk-amd64" \
        "/usr/lib/jvm/java-$version-openjdk-$version"; do
        if [ -x "$candidate/bin/javac" ]; then
            printf '%s' "$candidate"
            return 0
        fi
    done

    return 1
}

jdk17=$(find_jdk 17 || true)
jdk25=$(find_jdk 25 || true)
if [ -z "$jdk25" ]; then
    printf '%s\n' "Unable to locate a JDK 25 installation" >&2
    exit 1
fi

output=$(mktemp "${TMPDIR:-/tmp}/reckoning-toolchains.XXXXXX")

{
    printf '%s\n' '<?xml version="1.0" encoding="UTF-8"?>'
    printf '%s\n' '<toolchains xmlns="http://maven.apache.org/TOOLCHAINS/1.1.0">'
    if [ -n "$jdk17" ]; then
        printf '  <toolchain><type>jdk</type><provides><version>17</version></provides><configuration><jdkHome>%s</jdkHome></configuration></toolchain>\n' "$jdk17"
    fi
    printf '  <toolchain><type>jdk</type><provides><version>25</version></provides><configuration><jdkHome>%s</jdkHome></configuration></toolchain>\n' "$jdk25"
    printf '%s\n' '</toolchains>'
} > "$output"

printf '%s\n' "$output"
