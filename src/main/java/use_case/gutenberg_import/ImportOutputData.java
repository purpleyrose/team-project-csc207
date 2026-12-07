package use_case.gutenberg_import;

/** Summary of a successful Gutenberg book import. */
public class ImportOutputData {
    private final int bookId;
    private final String title;
    private final int importedTextLength;
    private final int corpusTextLength;
    private final int sourceCount;
    private final boolean readyForTraining;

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
