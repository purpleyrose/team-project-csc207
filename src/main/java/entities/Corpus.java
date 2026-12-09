package entities;

import java.util.ArrayList;
import java.util.List;

/** The text used for training, made up of one or more sources joined by newlines. */
public class Corpus {
    private final List<CorpusSource> sources;
    private final int minimumLength;

    /**
     * Creates a corpus with a minimum training length of 1.
     *
     * @param sources the sources in the corpus
     */
    public Corpus(List<CorpusSource> sources) {
        this(sources, 1);
    }

    /**
     * Creates a corpus.
     *
     * @param sources the sources in the corpus; copied defensively
     * @param minimumLength the minimum full-text length required for training
     */
    public Corpus(List<CorpusSource> sources, int minimumLength) {
        this.sources = List.copyOf(sources);
        this.minimumLength = minimumLength;
    }

    public List<CorpusSource> getSources() {
        return sources;
    }

    /**
     * Returns the text of every source joined with newlines, in order.
     *
     * @return the full corpus text
     */
    public String getFullText() {
        String fullText = "";
        boolean firstFile = true;

        for (CorpusSource source : sources) {
            if (!firstFile) {
                fullText += "\n";
            }
            fullText += source.getText();
            firstFile = false;
        }
        return fullText;
    }

    /**
     * Returns the length of the full corpus text.
     *
     * @return the number of characters in {@link #getFullText()}
     */
    public int size() {
        return getFullText().length();
    }

    /**
     * Returns whether the corpus has non-blank text at least the minimum length.
     *
     * @return true if the corpus can be used for training
     */
    public boolean isLargeEnoughToTrain() {
        String fullText = getFullText();
        return !fullText.isBlank() && fullText.length() >= minimumLength;
    }

    /**
     * Returns a new corpus containing all existing sources
     * plus the specified source.
     *
     * <p>Preserves the current minimum training length.
     *
     * @param source the source to add
     * @return a new corpus with the additional source
     */
    public Corpus withAddedSource(CorpusSource source) {
        List<CorpusSource> updatedSources =
                new ArrayList<>(sources);

        updatedSources.add(source);

        return new Corpus(updatedSources, minimumLength);
    }
}
