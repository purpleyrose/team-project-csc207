package data_access;

import entities.Corpus;
import java.io.IOException;
import java.io.InputStream;
import java.io.UncheckedIOException;
import java.nio.charset.StandardCharsets;
import java.util.Collections;
import use_case.train_model.TrainModelDataAccessInterface;

/**
 * TEMPORARY stand-in until Load Corpus is merged: gives Train Model the bundled
 * Tiny Shakespeare text (public domain, about 1 MB). Replace it with the real
 * corpus store in {@code AppBuilder}.
 */
public class PlaceholderCorpusDataAccessObject implements TrainModelDataAccessInterface {

    /** Where the bundled text lives on the classpath. */
    private static final String RESOURCE = "/corpus/tinyshakespeare.txt";

    /** The bundled text, read once. */
    private final String text = readResource();

    /** A corpus that returns the bundled text. */
    private final Corpus corpus = new Corpus(Collections.emptyList()) {
        @Override
        public String getFullText() {
            return text;
        }

        @Override
        public int size() {
            return text.length();
        }

        @Override
        public boolean isLargeEnoughToTrain() {
            return !text.isBlank();
        }
    };

    /**
     * Returns the placeholder corpus.
     *
     * @return the bundled corpus
     */
    @Override
    public Corpus getCorpus() {
        return corpus;
    }

    /** Reads the bundled text, or returns an empty string if it is missing. */
    private static String readResource() {
        try (InputStream in =
                PlaceholderCorpusDataAccessObject.class.getResourceAsStream(RESOURCE)) {
            return in == null ? "" : new String(in.readAllBytes(), StandardCharsets.UTF_8);
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }
}
