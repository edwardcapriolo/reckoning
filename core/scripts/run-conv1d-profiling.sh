#!/usr/bin/env bash
set -eu

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

OUTPUT_DIR="${CONV1D_PROFILE_DIR:-native/target/conv1d-profiling}"
mkdir -p "$OUTPUT_DIR"

export MAVEN_OPTS="${MAVEN_OPTS:--XX:TieredStopAtLevel=1}"

echo "Compiling Conv1D JMH benchmark"
mvn -q -pl native -am -DskipTests test-compile
mvn -q -pl native dependency:build-classpath \
  -Dmdep.includeScope=test \
  -Dmdep.outputFile=target/jmh-classpath.txt

JMH_CP="native/target/test-classes:native/target/classes:tensor/target/classes:math/target/classes:$(<native/target/jmh-classpath.txt)"
JAVA_ARGS=(
  --enable-native-access=ALL-UNNAMED
  --add-modules jdk.incubator.vector
  --add-opens java.base/java.nio=ALL-UNNAMED
  -Djdk.attach.allowAttachSelf=true
)
JMH_ARGS=(Conv1DJmhBenchmark -wi 5 -i 10 -f 2)

run_jmh() {
  local provider="$1"
  local profiler="$2"
  local provider_lower
  provider_lower="$(printf '%s' "$provider" | tr '[:upper:]' '[:lower:]')"
  local log="$OUTPUT_DIR/${provider_lower}-${profiler}.log"
  echo "Running provider=$provider profiler=$profiler"
  java "${JAVA_ARGS[@]}" -cp "$JMH_CP" org.openjdk.jmh.Main \
    "${JMH_ARGS[@]}" -p "provider=$provider" -prof "$profiler" \
    | tee "$log"
}

run_jmh PANAMA gc
run_jmh PANAMA stack
run_jmh SIMD gc
run_jmh SIMD stack

for provider in PANAMA SIMD; do
  provider_lower="$(printf '%s' "$provider" | tr '[:upper:]' '[:lower:]')"
  jfr_file="$OUTPUT_DIR/${provider_lower}.jfr"
  log="$OUTPUT_DIR/${provider_lower}-jfr.log"
  echo "Running provider=$provider with JFR"
  java "${JAVA_ARGS[@]}" -cp "$JMH_CP" org.openjdk.jmh.Main \
    "${JMH_ARGS[@]}" -p "provider=$provider" -f 1 \
    -jvmArgsAppend="-XX:StartFlightRecording=filename=$ROOT_DIR/$jfr_file,settings=profile" \
    | tee "$log"
done

echo
echo "Profiling output written to: $OUTPUT_DIR"
echo "Files to send:"
printf '  %s\n' "$OUTPUT_DIR"/*.log "$OUTPUT_DIR"/*.jfr
