package org.apache.commons.io.input;

import java.nio.charset.StandardCharsets;
import java.util.Arrays;
import java.util.Base64;
import java.util.stream.IntStream;
import org.junit.runner.JUnitCore;
import org.junit.runner.Request;
import org.junit.runner.Result;
import org.junit.platform.engine.support.descriptor.MethodSource;
import org.junit.platform.launcher.Launcher;
import org.junit.platform.launcher.core.LauncherDiscoveryRequestBuilder;
import org.junit.platform.launcher.core.LauncherFactory;
import org.junit.platform.launcher.listeners.SummaryGeneratingListener;
import org.junit.platform.launcher.listeners.TestExecutionSummary;

import static org.junit.platform.engine.discovery.DiscoverySelectors.selectMethod;
import static org.junit.platform.launcher.EngineFilter.includeEngines;

public final class Probe {
    static final int SET = 0, RAW = 1, AND = 2, XOR = 3, SUB = 4, AT_VALUE = 5;
    private static final int[][] specs = ProbeVariants.SPECS;
    private static final long[] visits = new long[specs.length];
    private static final long[] infections = new long[specs.length];
    private static final int[][] sites = IntStream.range(0, 5)
            .mapToObj(site -> IntStream.range(0, specs.length).filter(slot -> specs[slot][0] == site).toArray())
            .toArray(int[][]::new);
    private static int active;
    private static long singleReadEntries;

    static void singleRead() {
        singleReadEntries++;
    }

    static int mask(int raw) {
        return probe(0, raw & 0xFF, raw);
    }

    static int value(int site, int original) {
        return probe(site, original, original);
    }

    private static int probe(int site, int original, int raw) {
        int result = original;
        for (int slot : sites[site]) {
            int operand = specs[slot][2];
            int replacement;
            switch (specs[slot][1]) {
            case SET: replacement = operand; break;
            case RAW: replacement = raw; break;
            case AND: replacement = original & operand; break;
            case XOR: replacement = original ^ operand; break;
            case SUB: replacement = original > 1 ? Math.max(1, original - operand) : original; break;
            case AT_VALUE: replacement = original == operand ? original ^ 1 : original; break;
            default: throw new IllegalStateException("Unknown mutation operator");
            }
            visits[slot]++;
            if (replacement != original) {
                infections[slot]++;
            }
            if (active == slot) {
                result = replacement;
            }
        }
        return result;
    }

    private static String runVintage(Class<?> testClass, String test) {
        Result result = new JUnitCore().run(Request.method(testClass, test));
        if (result.getRunCount() != 1 || result.getIgnoreCount() != 0 ||
                result.getFailures().stream().anyMatch(failure -> !test.equals(failure.getDescription().getMethodName()))) {
            throw new IllegalStateException("Expected one named JUnit test, ran " + result.getRunCount());
        }
        return result.wasSuccessful() ? "" : result.getFailures().toString();
    }

    private static final class Jupiter {
        private static final Launcher launcher = LauncherFactory.create();

        static String run(Class<?> testClass, String test) {
            var request = LauncherDiscoveryRequestBuilder.request().selectors(selectMethod(testClass, test))
                    .filters(includeEngines("junit-jupiter")).build();
            var listener = new SummaryGeneratingListener();
            launcher.execute(request, listener);
            TestExecutionSummary result = listener.getSummary();
            if (result.getTestsStartedCount() != 1 || result.getTestsAbortedCount() != 0 ||
                    result.getTestsSkippedCount() != 0 || result.getContainersFailedCount() != 0 ||
                    result.getFailures().stream().anyMatch(failure -> !failure.getTestIdentifier().getSource()
                            .filter(source -> source instanceof MethodSource method && test.equals(method.getMethodName()))
                            .isPresent())) {
                throw new IllegalStateException("Expected one named JUnit Jupiter test: " + test);
            }
            return result.getTestsFailedCount() == 0 ? "" : result.getFailures().get(0).getException().toString();
        }
    }

    private static void run(Class<?> testClass, String test, int slot, int index) throws Exception {
        active = slot;
        Arrays.fill(visits, 0);
        Arrays.fill(infections, 0);
        singleReadEntries = 0;
        var method = testClass.getDeclaredMethod(test);
        long start = System.nanoTime();
        String failures;
        if (method.isAnnotationPresent(org.junit.Test.class)) {
            failures = runVintage(testClass, test);
        } else if (method.isAnnotationPresent(org.junit.jupiter.api.Test.class)) {
            failures = Jupiter.run(testClass, test);
        } else {
            throw new IllegalArgumentException("Expected a named JUnit test: " + test);
        }
        double seconds = (System.nanoTime() - start) / 1e9;
        boolean killed = !failures.isEmpty();
        if (!killed) {
            failures = "[]";
        }
        if (failures.length() > 1200) {
            failures = failures.substring(0, 1200);
        }
        String details = Base64.getEncoder().encodeToString(failures.getBytes(StandardCharsets.UTF_8));
        System.out.printf(java.util.Locale.ROOT, "AIREMT %d %s %.9f %d %s %s %s%n", index,
                killed ? "K" : "N", seconds, singleReadEntries,
                Arrays.toString(visits), Arrays.toString(infections), details);
    }

    public static void main(String[] args) throws Exception {
        Class<?> testClass = Class.forName(args[0]);
        for (int i = 1; i < args.length; i++) {
            String[] item = args[i].split(":", 2);
            run(testClass, item[1], Integer.parseInt(item[0]), i - 1);
        }
    }
}
