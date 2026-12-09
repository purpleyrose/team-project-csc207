package interface_adapter.gutenberg_search;

import java.beans.PropertyChangeListener;
import java.beans.PropertyChangeSupport;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;

/**
 * Observable presentation state for the Gutenberg search portion of the Corpus screen.
 * The view can register a PropertyChangeListener for the "state" property.
 *
 * <p>All state changes are made on Swing's event dispatch thread by the
 * controller and presenter. No Swing controls are referenced here.</p>
 */
public class SearchViewModel {

    /** The book metadata needed to display a result and later import the selected book. */
    public record BookResult(int id, String title, List<String> authors,
                             Map<String, String> formats) {
        /**
         * Validates the result and makes defensive copies of its collections.
         *
         * @throws NullPointerException if {@code title}, {@code authors} or {@code formats}
         *     is null
         */
        public BookResult {
            Objects.requireNonNull(title, "title");
            authors = List.copyOf(Objects.requireNonNull(authors, "authors"));
            formats = Map.copyOf(Objects.requireNonNull(formats, "formats"));
        }

        /** True when Gutendex advertises at least one plain-text edition. */
        public boolean hasPlainTextFormat() {
            return formats.keySet().stream().anyMatch(format ->
                    format.toLowerCase(Locale.ROOT).startsWith("text/plain"));
        }
    }

    /** A consistent snapshot that the Swing panel can render in one pass. */
    public record SearchState(List<BookResult> books, String message, boolean searching) {
        /**
         * Validates the snapshot and makes a defensive copy of the book list.
         *
         * @throws NullPointerException if {@code books} or {@code message} is null
         */
        public SearchState {
            books = List.copyOf(Objects.requireNonNull(books, "books"));
            Objects.requireNonNull(message, "message");
        }
    }

    private final PropertyChangeSupport changes = new PropertyChangeSupport(this);
    private SearchState state = new SearchState(List.of(), "", false);

    public SearchState getState() {
        return state;
    }

    /**
     * Registers a listener for changes to the "state" property.
     *
     * @param listener the listener to add
     */
    public void addPropertyChangeListener(PropertyChangeListener listener) {
        changes.addPropertyChangeListener(listener);
    }

    /**
     * Unregisters a previously added listener.
     *
     * @param listener the listener to remove
     */
    public void removePropertyChangeListener(PropertyChangeListener listener) {
        changes.removePropertyChangeListener(listener);
    }

    /** Called before a search starts; clears results from the previous query. */
    public void beginSearch() {
        updateState(new SearchState(List.of(), "Searching Project Gutenberg...", true));
    }

    /** Called by the presenter after a successful (possibly empty) search. */
    public void showResults(List<BookResult> books) {
        Objects.requireNonNull(books, "books");
        String message = books.isEmpty()
                ? "No books found."
                : books.size() + (books.size() == 1 ? " book found." : " books found.");
        updateState(new SearchState(books, message, false));
    }

    /** Called by the presenter after a failed search. */
    public void showError(String message) {
        updateState(new SearchState(List.of(), Objects.requireNonNull(message), false));
    }

    private void updateState(SearchState nextState) {
        SearchState oldState = state;
        state = Objects.requireNonNull(nextState);
        changes.firePropertyChange("state", oldState, nextState);
    }
}
