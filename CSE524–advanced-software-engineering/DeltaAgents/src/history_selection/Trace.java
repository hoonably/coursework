package gdm;
public final class Trace {
    public static boolean reached;
    public static boolean hit() {
        reached = true;
        return true;
    }
}
