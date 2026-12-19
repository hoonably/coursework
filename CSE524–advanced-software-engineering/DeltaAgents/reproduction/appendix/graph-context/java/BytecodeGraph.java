import java.io.*;
import java.nio.file.*;
import java.util.*;
import jdk.internal.org.objectweb.asm.*;
import jdk.internal.org.objectweb.asm.tree.*;
import jdk.internal.org.objectweb.asm.tree.analysis.*;

/** Extract source-line facts from the checked-out subject only, using OpenJDK 17's ASM. */
public final class BytecodeGraph implements Opcodes {
    record Node(String id, String file, int line, String method, boolean virtual) {}
    record Call(MethodInsnNode insn, String site, List<Set<String>> actuals) {}
    static final Map<String, ClassNode> classes = new TreeMap<>();
    static final Map<String, Method> methods = new TreeMap<>();
    static final Map<String, Node> nodes = new TreeMap<>();
    static final Set<String> edges = new TreeSet<>();
    static void edge(String a, String b, String kind) {
        if (a != null && b != null && !a.equals(b)) edges.add(a + "\t" + b + "\t" + kind);
    }
    static String key(ClassNode c, MethodNode m) { return c.name + "#" + m.name + m.desc; }

    static class Method {
        final ClassNode owner;
        final MethodNode method;
        final String key, file;
        final String[] at;
        final Map<AbstractInsnNode, Integer> params = new IdentityHashMap<>();
        final Map<Integer, Set<String>> paramUses = new HashMap<>();
        final Map<AbstractInsnNode, Call> calls = new IdentityHashMap<>();
        final Set<String> returns = new HashSet<>();
        final Set<String> valuesReturned = new HashSet<>();
        final String entry;
        Method(ClassNode c, MethodNode m) {
            owner = c; method = m; key = key(c, m);
            file = c.name.substring(0, c.name.lastIndexOf('/') + 1) + c.sourceFile;
            at = new String[m.instructions.size()];
            int line = 0, first = 0;
            for (int i=0; i<at.length; i++) {
                AbstractInsnNode insn = m.instructions.get(i);
                if (insn instanceof LineNumberNode ln) line = ln.line;
                if (insn.getOpcode() < 0 || line <= 0) continue;
                at[i] = key + "@" + line;
                nodes.putIfAbsent(at[i], new Node(at[i], file, line, key, false));
                if (first == 0) first = line;
            }
            entry = first > 0 ? key + "@entry" : null;
            if (entry != null) nodes.put(entry, new Node(entry, file, first, key, true));
        }
        String point(AbstractInsnNode insn) {
            int i = method.instructions.indexOf(insn);
            return i >= 0 ? at[i] : null;
        }
        int nextReal(int i) {
            while (i < at.length && method.instructions.get(i).getOpcode() < 0) i++;
            return i;
        }
        int target(LabelNode label) { return nextReal(method.instructions.indexOf(label)); }
        Set<String> sources(SourceValue v) {
            Set<String> r = new HashSet<>();
            for (AbstractInsnNode def : v.insns) {
                String from = params.containsKey(def) ? entry : point(def);
                if (from != null) r.add(from);
            }
            return r;
        }
        void reads(AbstractInsnNode i, SourceValue value) {
            String to = point(i);
            for (AbstractInsnNode def : value.insns) {
                Integer slot = params.get(def);
                if (slot == null) {
                    edge(point(def), to, "data");
                } else if (to != null) {
                    paramUses.computeIfAbsent(slot, k -> new HashSet<>()).add(to);
                    edge(entry, to, "data");
                }
            }
        }
        void actuals(MethodInsnNode i, List<? extends SourceValue> vs) {
            Call call = calls.computeIfAbsent(i, unused -> {
                List<Set<String>> byPosition = new ArrayList<>();
                for (int k=0; k<vs.size(); k++) byPosition.add(new HashSet<>());
                return new Call(i, point(i), byPosition);
            });
            for (int k=0; k<vs.size(); k++) call.actuals.get(k).addAll(sources(vs.get(k)));
        }
        void analyze() throws AnalyzerException {
            if (entry == null) return;
            Analyzer<SourceValue> a = new Analyzer<>(new DefUse(this));
            Frame<SourceValue>[] frames = a.analyze(owner.name, method);
            int exit = at.length;
            Map<Integer,Set<Integer>> succ = new TreeMap<>();
            for (int i=0; i<exit; i++) {
                AbstractInsnNode insn = method.instructions.get(i);
                int op = insn.getOpcode();
                if (op < 0 || frames[i] == null) continue;
                Set<Integer> out = new TreeSet<>();
                if (insn instanceof JumpInsnNode j) {
                    out.add(target(j.label));
                    if (op != GOTO) out.add(nextReal(i+1));
                } else if (insn instanceof TableSwitchInsnNode s) {
                    out.add(target(s.dflt));
                    for (LabelNode l : s.labels) out.add(target(l));
                } else if (insn instanceof LookupSwitchInsnNode s) {
                    out.add(target(s.dflt));
                    for (LabelNode l : s.labels) out.add(target(l));
                } else if (op >= IRETURN && op <= RETURN || op == ATHROW) {
                    out.add(exit);
                    if (op != ATHROW && at[i] != null) {
                        returns.add(at[i]);
                        if (op != RETURN) valuesReturned.add(at[i]);
                    }
                } else {
                    out.add(nextReal(i+1));
                }
                succ.put(i, out);
                for (int dest : out) if (dest < exit) edge(at[i], at[dest], "cfg");
                for (TryCatchBlockNode h : a.getHandlers(i) == null ? List.<TryCatchBlockNode>of() : a.getHandlers(i))
                    edge(at[i], at[target(h.handler)], "cfg_exception");
            }
            edge(entry, at[nextReal(0)], "cfg");
            control(succ);
        }
        // Classic postdominator/frontier construction on reachable normal instructions.
        void control(Map<Integer,Set<Integer>> succ) {
            int exit = at.length;
            List<Integer> reverse = new ArrayList<>(succ.keySet());
            Collections.reverse(reverse);
            Map<Integer,List<Integer>> pred = new HashMap<>();
            for (var e : succ.entrySet()) for (int t : e.getValue())
                pred.computeIfAbsent(t, k -> new ArrayList<>()).add(e.getKey());
            BitSet live = new BitSet(exit+1);
            var pending = new ArrayDeque<Integer>();
            pending.add(exit); live.set(exit);
            while (!pending.isEmpty()) {
                for (int p : pred.getOrDefault(pending.remove(), List.of())) if (!live.get(p)) {
                    live.set(p); pending.add(p);
                }
            }
            BitSet[] post = new BitSet[exit+1];
            for (int i : reverse) if (live.get(i)) post[i] = (BitSet) live.clone();
            post[exit] = new BitSet(); post[exit].set(exit);
            boolean change;
            do {
                change = false;
                for (int i : reverse) {
                    if (!live.get(i)) continue;
                    BitSet s = null;
                    for (int t : succ.get(i)) if (live.get(t)) {
                        if (s == null) s = (BitSet) post[t].clone(); else s.and(post[t]);
                    }
                    s.set(i);
                    if (!s.equals(post[i])) { post[i] = s; change = true; }
                }
            } while (change);
            for (int i : reverse) {
                if (!live.get(i) || succ.get(i).size() < 2) continue;
                for (int t : succ.get(i)) if (live.get(t)) {
                    BitSet deps = (BitSet) post[t].clone();
                    deps.andNot(post[i]);
                    for (int j=deps.nextSetBit(0); j>=0 && j<exit; j=deps.nextSetBit(j+1))
                        edge(at[i], at[j], "control");
                }
            }
            int head = nextReal(0);
            if (post[head] != null) for (int j=post[head].nextSetBit(0); j>=0 && j<exit; j=post[head].nextSetBit(j+1))
                edge(entry, at[j], "control");
        }
    }

    static class DefUse extends SourceInterpreter {
        final Method m;
        DefUse(Method m) { super(ASM8); this.m = m; }
        @Override public SourceValue newParameterValue(boolean instance, int slot, Type type) {
            LabelNode def = new LabelNode();
            m.params.put(def, slot);
            return new SourceValue(type.getSize(), def);
        }
        @Override public SourceValue copyOperation(AbstractInsnNode i, SourceValue v) {
            m.reads(i,v); return super.copyOperation(i,v);
        }
        @Override public SourceValue unaryOperation(AbstractInsnNode i, SourceValue v) {
            m.reads(i,v); return super.unaryOperation(i,v);
        }
        @Override public SourceValue binaryOperation(AbstractInsnNode i, SourceValue a, SourceValue b) {
            m.reads(i,a); m.reads(i,b); return super.binaryOperation(i,a,b);
        }
        @Override public SourceValue ternaryOperation(AbstractInsnNode i, SourceValue a, SourceValue b, SourceValue c) {
            m.reads(i,a); m.reads(i,b); m.reads(i,c); return super.ternaryOperation(i,a,b,c);
        }
        @Override public SourceValue naryOperation(AbstractInsnNode i, List<? extends SourceValue> vs) {
            for (SourceValue v : vs) m.reads(i,v);
            if (i instanceof MethodInsnNode call) m.actuals(call,vs);
            return super.naryOperation(i,vs);
        }
        @Override public void returnOperation(AbstractInsnNode i, SourceValue value, SourceValue expected) {
            m.reads(i,value);
        }
    }

    static boolean subtype(String name, String base) {
        if (name.equals(base)) return true;
        ClassNode c = classes.get(name);
        if (c == null) return false;
        if (c.superName != null && subtype(c.superName,base)) return true;
        for (String p : c.interfaces) if (subtype(p,base)) return true;
        return false;
    }
    static Method lookup(String owner, String signature) {
        Method m = methods.get(owner + "#" + signature);
        if (m != null) return m;
        ClassNode c = classes.get(owner);
        if (c == null) return null;
        if (c.superName != null) {
            Method sup = lookup(c.superName,signature);
            if (sup != null) return sup;
        }
        for (String p : c.interfaces) {
            Method sup = lookup(p,signature);
            if (sup != null) return sup;
        }
        return null;
    }
    static void link(Call call) {
        MethodInsnNode i = call.insn;
        if (call.site == null) return;
        String sig = i.name + i.desc;
        Set<Method> targets = new HashSet<>();
        targets.add(lookup(i.owner,sig));
        if (i.getOpcode() == INVOKEVIRTUAL || i.getOpcode() == INVOKEINTERFACE) {
            for (ClassNode c : classes.values()) if (subtype(c.name,i.owner)) targets.add(lookup(c.name,sig));
        }
        for (Method m : targets) if (m != null && m.entry != null) {
            edge(call.site,m.entry,"call");
            for (String ret : m.returns) edge(ret,call.site,"return");
            for (String ret : m.valuesReturned) edge(ret,call.site,"result");
            int slot = 0;
            Type[] types = Type.getArgumentTypes(i.desc);
            boolean receiver = i.getOpcode() != INVOKESTATIC;
            for (int k=0; k<call.actuals.size(); k++) {
                for (String from : call.actuals.get(k)) for (String to : m.paramUses.getOrDefault(slot,Set.of()))
                    edge(from,to,"argument");
                slot += k == 0 && receiver ? 1 : types[k - (receiver ? 1 : 0)].getSize();
            }
        }
    }
    public static void main(String[] args) throws Exception {
        try (var walk = Files.walk(Path.of(args[0]))) {
            for (Path p : walk.filter(f -> f.toString().endsWith(".class")).sorted().toList()) {
                ClassNode c = new ClassNode();
                new ClassReader(Files.readAllBytes(p)).accept(c,ClassReader.SKIP_FRAMES);
                classes.put(c.name,c);
            }
        }
        for (ClassNode c : classes.values()) for (MethodNode m : c.methods)
            methods.put(key(c,m),new Method(c,m));
        for (Method m : methods.values()) m.analyze();
        for (Method m : methods.values()) for (Call s : m.calls.values()) link(s);
        var out = new PrintWriter(new BufferedWriter(new OutputStreamWriter(System.out)));
        for (Node n : nodes.values())
            out.println("N\t" + n.id + "\t" + n.file + "\t" + n.line + "\t" + n.method + "\t" + n.virtual);
        for (String e : edges) out.println("E\t" + e);
        out.flush();
    }
}
