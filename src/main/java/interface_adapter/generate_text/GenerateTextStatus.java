package interface_adapter.generate_text;

/** The phases of a generation request shown on the Generate screen. */
public enum GenerateTextStatus {
    /** No generation request has started yet. */
    IDLE,

    /** Generation is in progress. */
    RUNNING,

    /** Generation finished successfully. */
    DONE,

    /** Generation ended with an error. */
    FAILED,

    /** Generation was stopped by the user. */
    STOPPED,
}
