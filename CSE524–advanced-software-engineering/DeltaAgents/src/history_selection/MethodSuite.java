import java.io.File;
import java.lang.reflect.Method;
import java.net.URL;
import java.net.URLClassLoader;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.HashSet;
import java.util.Set;
import java.util.TreeSet;
import junit.framework.TestCase;
import org.junit.Test;
import org.junit.runner.JUnitCore;
import org.junit.runner.Request;
import org.junit.runner.Result;
import org.junit.runner.notification.Failure;
import org.junit.runner.notification.RunListener;

public final class MethodSuite {
    private static final String PROJECT_PACKAGE =
        System.getProperty("gdm.projectPackage", "org.apache.commons.csv.");
    private static final boolean INCLUDE_JUNIT3 = Boolean.getBoolean("gdm.junit3");

    // Isolate project and test static state between methods, including failed class
    // initializers. JUnit and the observation marker stay in the parent loader.
    private static class ProjectLoader extends URLClassLoader {
        ProjectLoader(URL[] urls) { super(urls, MethodSuite.class.getClassLoader()); }
        @Override protected Class<?> loadClass(String name, boolean resolve) throws ClassNotFoundException {
            if (!name.startsWith(PROJECT_PACKAGE)) return super.loadClass(name, resolve);
            Class<?> type = findLoadedClass(name);
            if (type == null) type = findClass(name);
            if (resolve) resolveClass(type);
            return type;
        }
    }

    public static void main(String[] classes) throws Exception {
        String selection = System.getProperty("gdm.tests");
        Set<String> subset = selection == null ? null : new HashSet<>(Files.readAllLines(Path.of(selection)));
        Set<String> tests = new TreeSet<>();
        for (String name : classes) {
            Class<?> type = Class.forName(name, false, MethodSuite.class.getClassLoader());
            for (Method method : type.getMethods()) {
                String id = name + "#" + method.getName();
                boolean legacyTest = INCLUDE_JUNIT3 && TestCase.class.isAssignableFrom(type)
                    && method.getName().startsWith("test") && method.getParameterCount() == 0
                    && method.getReturnType() == void.class;
                if ((method.getAnnotation(Test.class) != null || legacyTest)
                        && (subset == null || subset.contains(id))) tests.add(id);
            }
        }
        String[] paths = System.getProperty("java.class.path").split(File.pathSeparator);
        URL[] urls = new URL[paths.length];
        for (int i=0; i<paths.length; i++) urls[i] = Path.of(paths[i]).toUri().toURL();
        for (String id : tests) System.out.println("GDM-TEST\t" + id);
        for (String id : tests) {
            try (ProjectLoader loader = new ProjectLoader(urls)) {
                String[] test = id.split("#", 2);
                Class<?> type = Class.forName(test[0], false, loader);
                gdm.Trace.reached = false;
                boolean[] skipped = {false};
                JUnitCore core = new JUnitCore();
                core.addListener(new RunListener() {
                    @Override public void testAssumptionFailure(Failure failure) { skipped[0] = true; }
                });
                Result run = core.run(Request.method(type, test[1]));
                boolean infrastructure = run.getFailures().stream().anyMatch(f ->
                    f.getException() instanceof LinkageError || f.getException() instanceof OutOfMemoryError ||
                    "initializationError".equals(f.getDescription().getMethodName()));
                String outcome = (run.getRunCount() != 1 || skipped[0] || infrastructure)
                    ? "UNKNOWN" : (run.wasSuccessful() ? "PASS" : "FAIL");
                System.out.println("GDM-OUT\t" + id + "\t" + outcome + "\t" + gdm.Trace.reached);
            }
        }
    }
}
