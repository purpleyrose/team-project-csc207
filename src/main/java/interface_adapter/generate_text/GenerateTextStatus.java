package interface_adapter.generate_text;

/** Phases of a generation request. The view paces the display of received tokens separately. */
public enum GenerateTextStatus {
    /** No generation request has started yet. */
    IDLE,

    /** Generation is in progress. */
    RUNNING,

    /** Generation finished successfully and all decoded pieces have been delivered. */
    DONE,

    /** Generation ended with an error. */
    FAILED,

    /** Generation was stopped by the user. */
    STOPPED,
}
