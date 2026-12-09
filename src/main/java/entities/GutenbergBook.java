package entities;

import java.util.List;
import java.util.Map;
import java.util.Objects;

/** Metadata about a book available through Project Gutenberg. */
public final class GutenbergBook {
    private final int id;
    private final String title;
    private final List<String> authors;
    private final Map<String, String> formats;

    /**
     * Creates book metadata, making defensive copies of the author list and format map.
     *
     * @param id the Project Gutenberg book id
     * @param title the book title
     * @param authors the book's authors
     * @param formats the available formats, keyed by MIME type and mapped to download URLs
     * @throws NullPointerException if {@code title}, {@code authors} or {@code formats} is null
     */
    public GutenbergBook(int id, String title,
                         List<String> authors, Map<String, String> formats) {
        this.id = id;
        this.title = Objects.requireNonNull(title);
        this.authors = List.copyOf(Objects.requireNonNull(authors));
        this.formats = Map.copyOf(Objects.requireNonNull(formats));
    }

    public int getId() {
        return id;
    }

    public String getTitle() {
        return title;
    }

    public List<String> getAuthors() {
        return authors;
    }

    public Map<String, String> getFormats() {
        return formats;
    }
}
