package use_case.gutenberg_search;

import java.util.List;
import java.util.Map;
import java.util.Objects;

/** Book metadata prepared for the presenter (no HTTP or JSON types). */
public class SearchBookOutputData {
    private final int id;
    private final String title;
    private final List<String> authors;
    private final Map<String, String> formats;

    /**
     * Creates book metadata for the presenter.
     *
     * @param id the Gutenberg book ID
     * @param title the book title
     * @param authors the book's authors (copied)
     * @param formats the available formats mapped to their URLs (copied)
     * @throws NullPointerException if {@code title}, {@code authors} or {@code formats} is null
     */
    public SearchBookOutputData(int id, String title,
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
