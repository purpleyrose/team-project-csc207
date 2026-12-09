package interface_adapter.gutenberg_import;

import java.beans.PropertyChangeListener;
import java.beans.PropertyChangeSupport;
import java.util.Objects;

/**
 * Observable presentation state for importing a Project Gutenberg book.
 * The Swing panel listens for changes to the "state" property.
 *
 * <p>Like SearchViewModel, this class contains no Swing components. The controller
 * and presenter update it on Swing's event dispatch thread.</p>
 */
public class ImportViewModel {

    /** The phases an import operation can be in. */
    public enum Status {
        IDLE, IMPORTING, SUCCESS, ERROR
    }

    /** Import details the future Corpus panel can show after a successful import. */
    public record ImportResult(int bookId, String title, int importedTextLength,
                               int corpusTextLength, int sourceCount,
                               boolean readyForTraining) {
        /**
         * Validates the import details.
         *
         * @throws NullPointerException if {@code title} is null
         */
        public ImportResult {
            Objects.requireNonNull(title, "title");
        }
    }

    /** One consistent snapshot of the import operation's display state. */
    public record ImportState(Status status, String message, ImportResult result) {
        /**
         * Validates the snapshot.
         *
         * @throws NullPointerException if {@code status} or {@code message} is null
         */
        public ImportState {
            Objects.requireNonNull(status, "status");
            Objects.requireNonNull(message, "message");
        }

        /**
         * Returns whether an import is currently in progress.
         *
         * @return true if the status is {@link Status#IMPORTING}
         */
        public boolean importing() {
            return status == Status.IMPORTING;
        }

        /**
         * Returns whether the last import succeeded.
         *
         * @return true if the status is {@link Status#SUCCESS}
         */
        public boolean successful() {
            return status == Status.SUCCESS;
        }
    }

    private final PropertyChangeSupport changes = new PropertyChangeSupport(this);
    private volatile ImportState state = new ImportState(Status.IDLE, "", null);

    public ImportState getState() {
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

    /** Clears the previous result before a new book download begins. */
    public void beginImport(String title) {
        Objects.requireNonNull(title, "title");
        updateState(new ImportState(Status.IMPORTING,
                "Importing \"" + title + "\"...", null));
    }

    /** Called by the presenter once the shared corpus has been updated. */
    public void showSuccess(ImportResult result) {
        Objects.requireNonNull(result, "result");
        updateState(new ImportState(Status.SUCCESS,
                "Imported \"" + result.title() + "\" into the corpus.", result));
    }

    /** Called by the presenter or controller after a failed import. */
    public void showError(String message) {
        updateState(new ImportState(Status.ERROR,
                Objects.requireNonNull(message, "message"), null));
    }

    private void updateState(ImportState nextState) {
        ImportState previous = state;
        state = Objects.requireNonNull(nextState, "nextState");
        changes.firePropertyChange("state", previous, nextState);
    }
}
