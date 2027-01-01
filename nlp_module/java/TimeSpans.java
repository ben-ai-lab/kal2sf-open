import edu.stanford.nlp.ling.CoreAnnotations;
import edu.stanford.nlp.pipeline.Annotation;
import edu.stanford.nlp.pipeline.StanfordCoreNLP;
import edu.stanford.nlp.time.TimeAnnotations;
import edu.stanford.nlp.time.TimeAnnotator;
import edu.stanford.nlp.util.CoreMap;
import java.io.*;
import java.util.*;
import static java.nio.charset.StandardCharsets.UTF_8;

// One base64-encoded sentence in, one JSON list of code-point spans out.
class TimeSpans {
    public static void main(String[] args) throws IOException {
        Properties props = new Properties();
        props.setProperty("annotators", "tokenize,ssplit,pos,lemma");
        props.setProperty("ssplit.isOneSentence", "true");
        props.setProperty("sutime.binders", "0");
        StanfordCoreNLP pipe = new StanfordCoreNLP(props);
        pipe.addAnnotator(new TimeAnnotator("sutime", props));
        BufferedReader input = new BufferedReader(new InputStreamReader(System.in, UTF_8));
        for (String line; (line = input.readLine()) != null;) {
            String text = new String(Base64.getDecoder().decode(line), UTF_8);
            Annotation doc = new Annotation(text);
            // Keep the probe's fixed reference date; only boundaries are used.
            doc.set(CoreAnnotations.DocDateAnnotation.class, "2000-01-01");
            pipe.annotate(doc);
            StringJoiner spans = new StringJoiner(",", "[", "]");
            for (CoreMap time : doc.get(TimeAnnotations.TimexAnnotations.class)) {
                int a = time.get(CoreAnnotations.CharacterOffsetBeginAnnotation.class);
                int b = time.get(CoreAnnotations.CharacterOffsetEndAnnotation.class);
                spans.add("[" + text.codePointCount(0, a) + "," + text.codePointCount(0, b) + "]");
            }
            System.out.println(spans);
        }
    }
}
