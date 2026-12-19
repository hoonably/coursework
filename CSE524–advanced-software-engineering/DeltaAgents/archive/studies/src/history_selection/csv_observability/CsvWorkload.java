import java.io.IOException;
import java.io.StringReader;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.util.HexFormat;
import org.apache.commons.csv.CSVFormat;
import org.apache.commons.csv.CSVParser;
import org.apache.commons.csv.CSVPrinter;
import org.apache.commons.csv.CSVRecord;

public final class CsvWorkload {
    static final String[] NAMES = {"DEFAULT", "RFC4180", "EXCEL", "TDF"};
    static final String[][] FIELDS = {
        {"red","green","blue"}, {"","middle",""}, {"a,b","q\"uote","column\tbreak"},
        {" padded "," x","z "}, {"two\nlines","한글","café"}, {"",""}
    };

    static CSVFormat format(int i) {
        switch (i) {
        case 0: return CSVFormat.DEFAULT;
        case 1: return CSVFormat.RFC4180;
        case 2: return CSVFormat.EXCEL;
        default: return CSVFormat.TDF;
        }
    }

    static String sample(int i, String d) {
        switch(i) {
        case 0: return "";
        case 1: return "a"+d+"b\n1"+d+"2\n";
        case 2: return d+"b"+d+"\r\n";
        case 3: return "\"a"+d+"b\""+d+"\"say \"\"hi\"\"\"\n";
        case 4: return "\"a\nb\""+d+"c\n";
        case 5: return " first "+d+" last \r\n";
        case 6: return "한글"+d+"café\n";
        case 7: return "a"+d+"b\r\n\r\nc"+d+"d\r\n";
        case 8: return "one"+d+"two";
        default: return "\" \""+d+"\"\"\r\n";
        }
    }

    static class Limit extends RuntimeException {}

    static String parse(String input, CSVFormat fmt) throws IOException {
        StringBuilder value = new StringBuilder();
        int records=0;
        for (CSVRecord record : new CSVParser(new StringReader(input),fmt)) {
            int size=record.size();
            if (++records>24 || size<0 || size>48) throw new Limit();
            value.append('R').append(size).append(':');
            for (int i=0; i<size; i++) {
                String field=record.get(i);
                if (field==null) value.append("N:");
                else {
                    if (field.length()>4096) throw new Limit();
                    value.append(field.length()).append(':').append(field);
                }
            }
        }
        return value.toString();
    }

    static String run(String mode, int f, int n) throws IOException {
        CSVFormat fmt=format(f);
        if (mode.equals("parse")) return parse(sample(n,f==3?"\t":","),fmt);
        StringBuilder out=new StringBuilder();
        CSVPrinter writer=new CSVPrinter(out,fmt);
        for (String field:FIELDS[n]) writer.print(field);
        writer.println();
        writer.flush();
        if (out.length()>4096) throw new Limit();
        return mode.equals("write") ? out.toString() : parse(out.toString(),fmt);
    }

    public static void main(String[] args) throws Exception {
        String mode=args[0];
        MessageDigest md=MessageDigest.getInstance("SHA-256");
        for(int f=0;f<NAMES.length;f++) {
            for(int n=0;n<(mode.equals("parse")?10:FIELDS.length);n++) {
                String id=mode+"/"+NAMES[f]+"/"+n;
                String value;
                try {
                    String output=run(mode,f,n);
                    value="OK/"+HexFormat.of().formatHex(md.digest(output.getBytes(StandardCharsets.UTF_8)));
                } catch (Limit exceeded) {
                    value="UNKNOWN";
                } catch (IOException | RuntimeException ex) {
                    value="EX/"+ex.getClass().getName();
                } catch (LinkageError | StackOverflowError ex) {
                    value="UNKNOWN";
                }
                System.out.println(id+" "+value);
            }
        }
    }
}
