package interface_adapter.load_corpus;

/**
 * Holds the message shown after a load attempt.
 */
public class LoadCorpusViewModel {
    private String message = "";

    public String getMessage(){
        return message;
    }

    public void setMessage(String message){
        this.message = message;
    }
}
