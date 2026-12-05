package interface_adapter.generate_text;

import java.util.ArrayList;
import java.util.List;
import java.util.function.Consumer;

/** Holds the Generate screen's state and notifies listeners after an update. */
public class GenerateTextViewModel {
    /** State shared by the presenter and the Generate view for successive requests. */
    private final GenerateTextState state = new GenerateTextState();
    /** Callbacks in registration order. */
    private final List<Runnable> listeners = new ArrayList<>();
    /** Save result listeners, separate from callbacks that advance token playback. */
    private final List<Consumer<String>> exportListeners = new ArrayList<>();

    /** Creates a view model with an idle generation state and no registered listeners. */
    public GenerateTextViewModel() {
    }

    /**
     * Returns the state shared by the presenter and the Generate view.
     *
     * @return the current {@link GenerateTextState}
     */
    public GenerateTextState getState() {
        return state;
    }

    /**
     * Registers a listener that can read the updated state when notified.
     *
     * @param listener the callback to run when {@link #fireStateChange()} is called
     */
    public void addListener(Runnable listener) {
        listeners.add(listener);
    }

    /**
     * Registers a callback for completed saves. Each callback runs on the presenter's thread.
     *
     * @param listener receives the failure message, or {@code null} on success
     */
    public void addExportListener(Consumer<String> listener) {
        exportListeners.add(listener);
    }

    /**
     * Delivers one save result. The generation status and queued text belong to a separate request.
     *
     * @param failure the message to display, or {@code null} when the save succeeded
     */
    public void finishExport(String failure) {
        for (Consumer<String> listener : exportListeners) {
            listener.accept(failure);
        }
    }

    /**
     * Runs listeners synchronously in registration order. A listener that updates
     * Swing components from a worker notification must schedule those changes on
     * the event dispatch thread.
     */
    public void fireStateChange() {
        for (Runnable listener : listeners) {
            listener.run();
        }
    }
}
