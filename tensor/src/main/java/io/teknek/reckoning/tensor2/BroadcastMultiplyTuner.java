package io.teknek.reckoning.tensor2;

import io.dropwizard.metrics5.MetricName;
import io.dropwizard.metrics5.MetricRegistry;
import io.dropwizard.metrics5.Meter;
import io.dropwizard.metrics5.Timer;

import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;
import jdk.incubator.vector.FloatVector;

/**
 * Small DIT-style selector for the two broadcast traversal implementations.
 *
 * <p>The state is deliberately separate from Dropwizard metrics: metrics are
 * observability, while this EWMA state drives candidate selection.</p>
 */
final class BroadcastMultiplyTuner {
    private static final double EPSILON = 0.05;
    private static final double ALPHA = 0.15;
    private final MetricRegistry metrics;
    private final Random random = new Random(0xBADC0DEL);
    private final Map<String, Map<BroadcastMultiplyStrategy, Stats>> states = new LinkedHashMap<>();
    private final Map<String, Map<BroadcastMultiplyStrategy, Meter>> choices = new LinkedHashMap<>();
    private final Map<String, Map<BroadcastMultiplyStrategy, Meter>> promotions = new LinkedHashMap<>();
    private final Map<String, Map<BroadcastMultiplyStrategy, Timer>> elapsed = new LinkedHashMap<>();

    BroadcastMultiplyTuner(MetricRegistry metrics) {
        this.metrics = metrics;
        for (String plan : List.of("broadcast-multiply.2d", "broadcast-multiply.nd",
                "broadcast-multiply.nd-tail")) {
            Map<BroadcastMultiplyStrategy, Meter> planChoices = new LinkedHashMap<>();
            Map<BroadcastMultiplyStrategy, Meter> planPromotions = new LinkedHashMap<>();
            Map<BroadcastMultiplyStrategy, Timer> planElapsed = new LinkedHashMap<>();
            for (BroadcastMultiplyStrategy candidate : BroadcastMultiplyStrategy.values()) {
                Map<String, String> tags = Map.of("plan", plan, "candidate", candidate.name());
                planChoices.put(candidate, metrics.meter(new MetricName("tensor2.multiply.tuner.choice", tags)));
                planPromotions.put(candidate,
                        metrics.meter(new MetricName("tensor2.multiply.tuner.selected", tags)));
                planElapsed.put(candidate,
                        metrics.timer(new MetricName("tensor2.multiply.tuner.elapsed", tags)));
            }
            choices.put(plan, planChoices);
            promotions.put(plan, planPromotions);
            elapsed.put(plan, planElapsed);
        }
    }

    static String plan(Multiply operation) {
        if (operation.output().dims() == 2) return "broadcast-multiply.2d";
        return operation.output().shape().last() % FloatVector.SPECIES_PREFERRED.length() == 0
                ? "broadcast-multiply.nd" : "broadcast-multiply.nd-tail";
    }

    synchronized BroadcastMultiplyStrategy choose(String plan) {
        Map<BroadcastMultiplyStrategy, Stats> state = states.computeIfAbsent(plan,
                ignored -> new LinkedHashMap<>(Map.of(
                        BroadcastMultiplyStrategy.OFFSET, new Stats(),
                        BroadcastMultiplyStrategy.COORDINATE, new Stats())));
        for (BroadcastMultiplyStrategy candidate : List.of(BroadcastMultiplyStrategy.OFFSET,
                BroadcastMultiplyStrategy.COORDINATE)) {
            if (state.get(candidate).count == 0) {
                choices.get(plan).get(candidate).mark();
                return candidate;
            }
        }
        BroadcastMultiplyStrategy selected = random.nextDouble() < EPSILON
                ? BroadcastMultiplyStrategy.values()[random.nextInt(2)]
                : state.entrySet().stream().min((a, b) -> Double.compare(a.getValue().ewma, b.getValue().ewma))
                        .orElseThrow().getKey();
        choices.get(plan).get(selected).mark();
        return selected;
    }

    synchronized boolean observe(String plan, BroadcastMultiplyStrategy candidate, long elapsedNanos) {
        Stats stats = states.get(plan).get(candidate);
        BroadcastMultiplyStrategy previous = best(states.get(plan));
        stats.count++;
        stats.ewma = stats.count == 1 ? elapsedNanos : ALPHA * elapsedNanos + (1.0 - ALPHA) * stats.ewma;
        elapsed.get(plan).get(candidate).update(elapsedNanos, java.util.concurrent.TimeUnit.NANOSECONDS);
        BroadcastMultiplyStrategy selected = best(states.get(plan));
        boolean promoted = previous != selected;
        if (promoted) promotions.get(plan).get(selected).mark();
        return promoted;
    }

    private static BroadcastMultiplyStrategy best(Map<BroadcastMultiplyStrategy, Stats> state) {
        return state.entrySet().stream()
                .filter(entry -> entry.getValue().count > 0)
                .min((a, b) -> Double.compare(a.getValue().ewma, b.getValue().ewma))
                .map(Map.Entry::getKey)
                .orElse(BroadcastMultiplyStrategy.OFFSET);
    }

    private static final class Stats {
        long count;
        double ewma;
    }
}
