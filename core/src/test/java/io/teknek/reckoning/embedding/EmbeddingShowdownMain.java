package io.teknek.reckoning.embedding;

import com.fasterxml.jackson.databind.JsonNode;
import io.teknek.reckoning.JsonUtils;
import io.teknek.reckoning.model.AbstractModel;
import io.teknek.reckoning.model.AutoModelForEmbeddings;

import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

/** Runs the Java side of the reproducible EmbeddingGemma 2 benchmark. */
public final class EmbeddingShowdownMain {
    private EmbeddingShowdownMain() {
    }

    public static void main(String[] args) throws Exception {
        Options options = Options.parse(args);
        Files.createDirectories(options.output.toAbsolutePath().getParent());
        List<Case> cases = readCases(options.corpus);
        long[] samples = new long[cases.size() * options.iterations];
        List<Result> results = new ArrayList<>();
        long tokenCount = 0;
        int sampleIndex = 0;

        try (AbstractModel model = AutoModelForEmbeddings.newBuilder(options.modelDirectory)
                .buildLocalEmbeddingModel()) {
            for (Case value : cases) {
                int[] tokenIds = model.getTokenizer().encode(value.text()).inputIds();
                float[] embedding = model.embed(value.text(), PoolingType.AVG);
                results.add(new Result(value.id(), tokenIds, embedding, sha256Floats(embedding)));
            }
            for (int warmup = 0; warmup < options.warmup; warmup++) {
                for (Case value : cases) model.embed(value.text(), PoolingType.AVG);
            }
            for (int iteration = 0; iteration < options.iterations; iteration++) {
                for (Case value : cases) {
                    long start = System.nanoTime();
                    model.embed(value.text(), PoolingType.AVG);
                    samples[sampleIndex++] = System.nanoTime() - start;
                    tokenCount += model.getTokenizer().encode(value.text()).inputIds().length;
                }
            }
        }

        Map<String, Object> report = new LinkedHashMap<>();
        report.put("engine", "reckoning-java");
        report.put("model", options.modelDirectory.toString());
        report.put("corpus", options.corpus.toString());
        report.put("cases", results);
        report.put("iterations", options.iterations);
        report.put("warmup", options.warmup);
        report.put("stats", stats(samples, tokenCount));
        JsonUtils.om.writeValue(options.output.toFile(), report);
        Map<String, Object> stats = stats(samples, tokenCount);
        System.out.printf(Locale.ROOT,
                "java cases=%d iterations=%d mean_ms=%.3f p50_ms=%.3f p95_ms=%.3f p99_ms=%.3f embeddings_s=%.1f tokens_s=%.1f output=%s%n",
                cases.size(), options.iterations, stats.get("mean_ms"), stats.get("p50_ms"),
                stats.get("p95_ms"), stats.get("p99_ms"), stats.get("embeddings_s"),
                stats.get("tokens_s"), options.output);
    }

    private static List<Case> readCases(Path corpus) throws Exception {
        List<Case> result = new ArrayList<>();
        for (String line : Files.readAllLines(corpus)) {
            if (!line.isBlank()) {
                JsonNode node = JsonUtils.om.readTree(line);
                result.add(new Case(node.get("id").asText(), node.get("text").asText()));
            }
        }
        if (result.isEmpty()) throw new IllegalArgumentException("Corpus is empty: " + corpus);
        return result;
    }

    private static Map<String, Object> stats(long[] samples, long tokenCount) {
        long[] sorted = samples.clone();
        Arrays.sort(sorted);
        double seconds = Arrays.stream(samples).sum() / 1_000_000_000.0;
        Map<String, Object> result = new LinkedHashMap<>();
        result.put("count", samples.length);
        result.put("mean_ms", seconds * 1000.0 / samples.length);
        result.put("p50_ms", percentile(sorted, 0.50));
        result.put("p95_ms", percentile(sorted, 0.95));
        result.put("p99_ms", percentile(sorted, 0.99));
        result.put("embeddings_s", samples.length / seconds);
        result.put("tokens_s", tokenCount / seconds);
        return result;
    }

    private static double percentile(long[] sorted, double percentile) {
        int index = Math.min(sorted.length - 1, Math.max(0, (int) Math.ceil(percentile * sorted.length) - 1));
        return sorted[index] / 1_000_000.0;
    }

    private static String sha256Floats(float[] values) throws Exception {
        MessageDigest digest = MessageDigest.getInstance("SHA-256");
        for (float value : values) {
            int bits = Float.floatToIntBits(value);
            digest.update((byte) (bits >>> 24));
            digest.update((byte) (bits >>> 16));
            digest.update((byte) (bits >>> 8));
            digest.update((byte) bits);
        }
        StringBuilder result = new StringBuilder();
        for (byte value : digest.digest()) result.append(String.format(Locale.ROOT, "%02x", value));
        return result.toString();
    }

    private record Case(String id, String text) {
    }

    private record Result(String id, int[] tokenIds, float[] embedding, String embeddingBitsSha256) {
    }

    private record Options(Path modelDirectory, Path corpus, Path output, int warmup, int iterations) {
        static Options parse(String[] args) {
            Path model = null;
            Path corpus = Path.of("core/src/test/resources/embedding-showdown.jsonl");
            Path output = Path.of("core/target/embedding-showdown-java.json");
            int warmup = 3;
            int iterations = 10;
            for (int i = 0; i < args.length; i++) {
                switch (args[i]) {
                    case "--model-dir" -> model = Path.of(args[++i]);
                    case "--corpus" -> corpus = Path.of(args[++i]);
                    case "--output" -> output = Path.of(args[++i]);
                    case "--warmup" -> warmup = Integer.parseInt(args[++i]);
                    case "--iterations" -> iterations = Integer.parseInt(args[++i]);
                    case "--pool-size" -> i++;
                    default -> throw new IllegalArgumentException("Unknown argument " + args[i]);
                }
            }
            if (model == null) throw new IllegalArgumentException("--model-dir is required");
            return new Options(model, corpus, output, warmup, iterations);
        }
    }
}
