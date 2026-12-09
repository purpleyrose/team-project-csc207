package use_case.gutenberg_import;

/** Summary of a successful Gutenberg book import. */
public class ImportOutputData {
    private final int bookId;
    private final String title;
    private final int importedTextLength;
    private final int corpusTextLength;
    private final int sourceCount;
    private final boolean readyForTraining;

    /**
     * Creates a summary of a successful import.
     *
     * @param bookId the Gutenberg ID of the imported book
     * @param title the title of the imported book
     * @param importedTextLength the length of the cleaned imported text
     * @param corpusTextLength the total length of the updated corpus
     * @param sourceCount the number of sources in the updated corpus
     * @param readyForTraining whether the updated corpus is large enough to train on
     */
    public ImportOutputData(int bookId, String title, int importedTextLength,
                            int corpusTextLength, int sourceCount,
                            boolean readyForTraining) {
        this.bookId = bookId;
        this.title = title;
        this.importedTextLength = importedTextLength;
        this.corpusTextLength = corpusTextLength;
        this.sourceCount = sourceCount;
        this.readyForTraining = readyForTraining;
    }

    public int getBookId() {
        return bookId;
    }

    public String getTitle() {
        return title;
    }

    public int getImportedTextLength() {
        return importedTextLength;
    }

    public int getCorpusTextLength() {
        return corpusTextLength;
    }

    public int getSourceCount() {
        return sourceCount;
    }

    public boolean isReadyForTraining() {
        return readyForTraining;
    }
}
