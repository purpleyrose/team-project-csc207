package interface_adapter.generate_text;

import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;

import java.util.ArrayList;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;

/**
 * Unit tests for {@link GenerateTextPresenter}.
 *
 * <p>A listener on the real {@link GenerateTextViewModel} records what the view
 * can read each time the presenter publishes an update.</p>
 */
class GenerateTextPresenterTest {

    private GenerateTextPresenter presenter;
    private final List<String> displayedText = new ArrayList<>();
    private final List<GenerateTextStatus> statuses = new ArrayList<>();
    private final List<String> errorMessages = new ArrayList<>();

    @BeforeEach
    void setUp() {
        GenerateTextViewModel viewModel = new GenerateTextViewModel();
        presenter = new GenerateTextPresenter(viewModel);
        GenerateTextState state = viewModel.getState();

        viewModel.addListener(() -> {
            displayedText.add(state.getGeneratedText());
            statuses.add(state.getStatus());
            errorMessages.add(state.getErrorMessage());
        });
    }

    // --- Progress and success ---

    @Test
    void listenersSeeEachChunkInOrderAndThenCompletion() {
        presenter.prepareProgressView("Hello");
        presenter.prepareProgressView(" world");
        presenter.prepareSuccessView();

        assertEquals(List.of("Hello", "Hello world", "Hello world"), displayedText);
        assertEquals(List.of(GenerateTextStatus.RUNNING, GenerateTextStatus.RUNNING,
                GenerateTextStatus.DONE), statuses);
        assertEquals(List.of("", "", ""), errorMessages);
    }

    @Test
    void progressPreservesWhitespaceOnlyChunksAndUnicodeText() {
        presenter.prepareProgressView("Café");
        presenter.prepareProgressView("\n\t");
        presenter.prepareProgressView("雪");

        assertEquals(List.of("Café", "Café\n\t", "Café\n\t雪"), displayedText);
    }

    @Test
    void stopKeepsPartialTextAndNotifiesListeners() {
        presenter.prepareProgressView("To be");
        presenter.prepareStoppedView();

        assertEquals(List.of("To be", "To be"), displayedText);
        assertEquals(List.of(GenerateTextStatus.RUNNING, GenerateTextStatus.STOPPED), statuses);
        assertEquals(List.of("", ""), errorMessages);
    }

    // --- Failure ---

    @Test
    void failureBeforeFirstChunkPublishesTheErrorWithEmptyOutput() {
        String message = "Train or load a model before generating text.";

        presenter.prepareFailureView(message);

        assertEquals(List.of(""), displayedText);
        assertEquals(List.of(GenerateTextStatus.FAILED), statuses);
        assertEquals(List.of(message), errorMessages);
    }

    @Test
    void failureAfterProgressKeepsPartialTextAndPublishesTheError() {
        String message = "The model could not generate text.";
        presenter.prepareProgressView("First line\n");

        presenter.prepareFailureView(message);

        assertEquals(List.of("First line\n", "First line\n"), displayedText);
        assertEquals(List.of(GenerateTextStatus.RUNNING, GenerateTextStatus.FAILED), statuses);
        assertEquals(List.of("", message), errorMessages);
    }

    // --- Subsequent requests ---

    @Test
    void requestAfterFailureStreamsFreshTextAndClearsThePreviousError() {
        presenter.prepareProgressView("Partial");
        presenter.prepareFailureView("Generation failed.");

        presenter.prepareProgressView("Fresh");
        presenter.prepareSuccessView();

        assertEquals(List.of("Partial", "Partial", "Fresh", "Fresh"), displayedText);
        assertEquals(List.of("", "Generation failed.", "", ""), errorMessages);
        assertEquals(List.of(GenerateTextStatus.RUNNING, GenerateTextStatus.FAILED,
                GenerateTextStatus.RUNNING, GenerateTextStatus.DONE), statuses);
    }

    @Test
    void failureOnANewRequestDoesNotDisplayTextFromTheLastSuccess() {
        presenter.prepareProgressView("Previous output");
        presenter.prepareSuccessView();

        presenter.prepareFailureView("Enter a prompt before generating text.");

        assertEquals(List.of("Previous output", "Previous output", ""), displayedText);
        assertEquals(List.of(GenerateTextStatus.RUNNING, GenerateTextStatus.DONE,
                GenerateTextStatus.FAILED), statuses);
        assertEquals(List.of("", "", "Enter a prompt before generating text."), errorMessages);
    }

    @Test
    void secondGenerationStartsWithFreshText() {
        presenter.prepareProgressView("First");
        presenter.prepareSuccessView();

        presenter.prepareProgressView("Second");
        presenter.prepareSuccessView();

        assertEquals(List.of("First", "First", "Second", "Second"), displayedText);
        assertEquals(List.of(GenerateTextStatus.RUNNING, GenerateTextStatus.DONE,
                GenerateTextStatus.RUNNING, GenerateTextStatus.DONE), statuses);
    }
}
