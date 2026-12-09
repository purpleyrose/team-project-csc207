package interface_adapter.load_corpus;

import java.beans.PropertyChangeListener;
import java.beans.PropertyChangeSupport;
import use_case.load_corpus.LoadCorpusOutputData;

/**
 * Holds the message shown after a load attempt.
 */
public class LoadCorpusViewModel {
    private String message = "";
    private final PropertyChangeSupport changes = new PropertyChangeSupport(this);
    private LoadCorpusOutputData corpus;

    public String getMessage() {
        return message;
    }

    /**
     * Updates the status message and notifies listeners when the message changes.
     *
     * @param message the new status message to display
     */
    public void setMessage(String message) {
        String oldMessage = this.message;
        this.message = message;
        changes.firePropertyChange("message", oldMessage, message);
    }

    /**
     * Stores the updated corpus summary adn notifies listeners.
     *
     * @param corpus the latest corpus , which includes its sources, stats, and preview
     */
    public void setCorpus(LoadCorpusOutputData corpus) {
        LoadCorpusOutputData oldCorpus = this.corpus;
        this.corpus = corpus;
        changes.firePropertyChange("corpus", oldCorpus, corpus);
    }

    /**
     * Registers a listener to receiver status message updates.
     *
     * @param listener the listener to notify when the message changes.
     */
    public void addPropertyChangeListener(PropertyChangeListener listener) {
        changes.addPropertyChangeListener(listener);
    }
}
