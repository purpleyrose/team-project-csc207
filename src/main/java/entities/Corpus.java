package entities;

import java.util.List;

/**
 * Holds the text sources that make up a training model.
 */
public class Corpus {
    private final List<Corpus> sources;
    private final int minimumLength;

    public Corpus(List<Corpus> sources){
        this(sources, 1);
    }

    public Corpus(List<Corpus> sources, int minimumLength){
        this.sources = List.copyOf(sources);
        this.minimumLength = minimumLength;
    }

    public List<Corpus> getSource(){
        return sources;
    }

    /**
     * Combines source texts in order with a new line between them.
     */
    public String getFullText(){
        String fullText = "";
        boolean firstFile = true;

        for(CourpusSource source : sources){
            if(!firstFile){
                fullText += "/n";
            }

            fullText += source.getText();
            firstFile = false;
        }

        return fullText;
    }

    public int size(){
        return getSource().length();
    }

    public boolean isLargeEnoughToTrain(){
        String fullText = getFullText();
        return !fullText.isBlank() && fullText.length() >= minimumLength;
    }
}
