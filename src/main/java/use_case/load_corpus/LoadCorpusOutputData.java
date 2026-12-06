package use_case.load_corpus;

/**
 * Holds the file counts and text lengths after a successful load.
 */
public class LoadCorpusOutputData {
    public int fileCount;
    public int textLength;

    public LoadCorpusOutputData(int fileCount, int textLength) {
        this.fileCount = fileCount;
        this.textLength = textLength;
    }

    public int getFileCount(){
        return fileCount;
    }

    public int getTextLength(){
        return textLength;
    }
}
