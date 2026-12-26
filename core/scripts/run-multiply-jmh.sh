#!/usr/bin/env bash
set -eu

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

export MAVEN_OPTS="${MAVEN_OPTS:--XX:TieredStopAtLevel=1}"

mvn -q -pl native -am -DskipTests test-compile
mvn -q -pl native dependency:build-classpath \
  -Dmdep.includeScope=test \
  -Dmdep.outputFile=target/jmh-classpath.txt

JMH_CP="native/target/test-classes:native/target/classes:tensor/target/classes:math/target/classes:$(<native/target/jmh-classpath.txt)"

java \
  --enable-native-access=ALL-UNNAMED \
  --add-modules jdk.incubator.vector \
  --add-opens java.base/java.nio=ALL-UNNAMED \
  -cp "$JMH_CP" \
  org.openjdk.jmh.Main \
  BroadcastBench \
  -t 1 \
  -f 1 \
  -wi 4 \
  -w 250ms \
  -i 6 \
  -r 250ms \
  -prof gc
