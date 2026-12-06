package use_case.export_text;

/**
 * The file selection and the text visible when the user clicked Save Output.
 *
 * @param destination the selected path and the user's overwrite decision
 * @param displayedText the continuation to save, including whitespace and line breaks
 */
public record ExportTextInputData(ExportDestination destination, String displayedText) {
}
