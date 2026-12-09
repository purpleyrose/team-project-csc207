package interface_adapter.save_load_model;

/**
 * What the screen shows about the most recent save or load. Immutable, so a view
 * can read it from any thread.
 *
 * @param status  the outcome
 * @param message the text to show, or an empty string when {@code status} is
 *     {@link SaveLoadModelStatus#IDLE}
 */
public record SaveLoadModelState(SaveLoadModelStatus status, String message) {

    /** The state before any save or load. */
    public static final SaveLoadModelState IDLE =
            new SaveLoadModelState(SaveLoadModelStatus.IDLE, "");

    /**
     * Creates a state.
     *
     * @throws IllegalArgumentException if either argument is {@code null}
     */
    public SaveLoadModelState {
        if (status == null || message == null) {
            throw new IllegalArgumentException("status and message must not be null");
        }
    }
}
