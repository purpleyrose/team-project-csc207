package entities;

import java.util.List;

/** One piece of text in a corpus, with its title, origin and optional Gutenberg metadata. */
public class CorpusSource {
    private final String title;

    private final SourceType sourceType;

    private final String text;

    private final Integer gutenbergId;
    private final List<String> authors;

    /**
     * Creates a corpus source without Gutenberg metadata.
     *
     * @param title the source's title
     * @param sourceType where the text came from
     * @param text the source's text
     */
    public CorpusSource(String title, SourceType sourceType, String text) {
        this(title, sourceType, text, null, List.of());
    }

    /**
     * Creates a corpus source with optional Gutenberg metadata.
     */
    public CorpusSource(
            String title,
            SourceType sourceType,
            String text,
            Integer gutenbergId,
            List<String> authors) {

        this.title = title;
        this.sourceType = sourceType;
        this.text = text;
        this.gutenbergId = gutenbergId;
        this.authors = List.copyOf(authors);
    }

    public String getText() {
        return text;
    }

    public String getTitle() {
        return title;
    }

    public SourceType getSourceType() {
        return sourceType;
    }

    public Integer getGutenbergId() {
        return gutenbergId;
    }

    public List<String> getAuthors() {
        return authors;
    }

}
