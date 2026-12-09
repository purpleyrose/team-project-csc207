package view;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static view.GenerateTextTestControls.field;
import static view.GenerateTextTestControls.onEdt;
import static view.GenerateTextTestControls.outputOf;
import static view.GenerateTextTestControls.requireControl;
import static view.GenerateTextTestControls.requireLabel;
import static view.GenerateTextTestControls.textAtStatus;

import data_access.LocalGeneratedTextWriter;
import interface_adapter.export_text.ExportTextController;
import interface_adapter.export_text.ExportTextPresenter;
import interface_adapter.generate_text.GenerateTextController;
import interface_adapter.generate_text.GenerateTextPresenter;
import interface_adapter.generate_text.GenerateTextViewModel;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import javax.swing.JButton;
import javax.swing.JLabel;
import javax.swing.JTextArea;
import javax.swing.SwingUtilities;
import javax.swing.event.DocumentEvent;
import javax.swing.event.DocumentListener;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.NullAndEmptySource;
import org.junit.jupiter.params.provider.ValueSource;
import use_case.export_text.ExportDestination;
import use_case.export_text.ExportTextInteractor;
import use_case.generate_text.GenerateTextInputData;

/** Tests the Generate form, streamed output and the text available to save after Stop. */
class GenerateTextViewTest {

    @Test
    void stoppedUpdateKeepsOnlyTextAlreadyVisible() throws Exception {
        SwingUtilities.invokeAndWait(() -> {
            GenerateTextViewModel model = new GenerateTextViewModel();
            GenerateTextPresenter presenter = new GenerateTextPresenter(model);
            model.getState().startGeneration();
            presenter.prepareProgressView("First");
            GenerateTextView view = new GenerateTextView(model);

            JLabel heading = requireLabel(view, "Generated text");
            JTextArea output = (JTextArea) heading.getLabelFor();
            assertEquals("First", output.getText());

            presenter.prepareProgressView(" second");
            assertEquals("First", output.getText());
            presenter.prepareStoppedView();

            assertEquals("First", output.getText());
            requireLabel(view, "Stopped");
        });
    }

    @ParameterizedTest(name = "Stop with workerFinished={0}")
    @ValueSource(booleans = {false, true})
    void stopClickKeepsVisibleTextAndAllowsAnotherRun(boolean workerFinished) throws Exception {
        SwingUtilities.invokeAndWait(() -> {
            GenerateTextViewModel model = new GenerateTextViewModel();
            GenerateTextPresenter presenter = new GenerateTextPresenter(model);
            model.getState().startGeneration();
            presenter.prepareProgressView("First");
            GenerateTextView view = new GenerateTextView(model);

            AtomicBoolean stopCalled = new AtomicBoolean();
            view.setGenerateTextController(new GenerateTextController(
                    request -> presenter.prepareSuccessView()) {
                @Override
                public void stop() {
                    stopCalled.set(true);
                }
            });

            JButton stop = requireControl(view, JButton.class, "Stop");
            final JButton generate = requireControl(view, JButton.class, "Generate");
            final JTextArea output = (JTextArea) requireLabel(view, "Generated text").getLabelFor();

            presenter.prepareProgressView(" queued");
            if (workerFinished) {
                presenter.prepareSuccessView();
            }

            assertTrue(stop.isEnabled());
            stop.doClick(0);
            assertEquals(!workerFinished, stopCalled.get());

            if (!workerFinished) {
                requireLabel(view, "Stopping");
                assertFalse(generate.isEnabled());
                assertFalse(stop.isEnabled());
                presenter.prepareProgressView(" late");
                presenter.prepareSuccessView();
            }

            assertEquals("First", output.getText());
            requireLabel(view, "Stopped");
            assertFalse(stop.isEnabled());
            assertTrue(generate.isEnabled());

            JTextArea prompt = (JTextArea) requireLabel(view, "Prompt").getLabelFor();
            prompt.setText("New prompt");
            generate.doClick(0);
            assertEquals("", output.getText());
            requireLabel(view, "Running");
        });
    }

    @Test
    void standaloneViewStartsIdleAndDisconnected() throws Exception {
        SwingUtilities.invokeAndWait(() -> {
            GenerateTextView view = new GenerateTextView();
            final JButton generate = requireControl(view, JButton.class, "Generate");

            assertEquals("Generate", view.getViewName());
            requireLabel(view, "Idle");
            assertEquals("", outputOf(view).getText());
            assertFalse(outputOf(view).isEditable());
            assertFalse(generate.isEnabled());
            assertFalse(requireControl(view, JButton.class, "Stop").isEnabled());

            view.setGenerateTextController(new GenerateTextController(request -> { }));
            assertTrue(generate.isEnabled());

            view.setGenerateTextController(null);
            assertFalse(generate.isEnabled());
        });
    }

    @ParameterizedTest
    @CsvSource({
        "Maximum new tokens, 1.5, Maximum new tokens must be a whole number.",
        "Temperature, cold, Temperature must be a number.",
        "Temperature, NaN, Temperature must be a finite number.",
        "Temperature, Infinity, Temperature must be a finite number.",
        "Write speed (tokens per second), fast, Write speed must be a whole number.",
        "Write speed (tokens per second), 0, Write speed must be at least 1 token per second."
    })
    void invalidFieldShowsItsErrorAndPreservesOutput(String caption, String value, String error)
            throws Exception {
        SwingUtilities.invokeAndWait(() -> {
            GenerateTextViewModel model = new GenerateTextViewModel();
            GenerateTextPresenter presenter = new GenerateTextPresenter(model);
            presenter.prepareProgressView("Earlier output");
            presenter.prepareSuccessView();

            GenerateTextView view = new GenerateTextView(model);
            AtomicBoolean submitted = new AtomicBoolean();
            view.setGenerateTextController(refusingController(submitted));

            field(view, caption).setText(value);
            requireControl(view, JButton.class, "Generate").doClick(0);

            assertFalse(submitted.get());
            assertEquals("Earlier output", outputOf(view).getText());
            requireLabel(view, "Done");
            assertTrue(requireLabel(view, error).getParent().isVisible());
        });
    }

    @Test
    void busyControllerRestoresVisibleOutputAndOffersRetry() throws Exception {
        SwingUtilities.invokeAndWait(() -> {
            GenerateTextViewModel model = new GenerateTextViewModel();
            GenerateTextPresenter presenter = new GenerateTextPresenter(model);
            presenter.prepareProgressView("Earlier output");
            presenter.prepareSuccessView();

            GenerateTextView view = new GenerateTextView(model);
            AtomicBoolean submitted = new AtomicBoolean();
            view.setGenerateTextController(refusingController(submitted));
            JButton generate = requireControl(view, JButton.class, "Generate");
            generate.doClick(0);

            assertTrue(submitted.get());
            assertEquals("Earlier output", outputOf(view).getText());
            requireLabel(view, "Failed");
            assertTrue(requireLabel(view, "The previous request is still finishing. Try again.")
                    .getParent().isVisible());
            assertTrue(generate.isEnabled());
        });
    }

    private static GenerateTextController refusingController(AtomicBoolean submitted) {
        return new GenerateTextController(request -> { }) {
            @Override
            public boolean execute(String prompt, int maxTokens, float temperature) {
                submitted.set(true);
                return false;
            }
        };
    }

    @ParameterizedTest
    @ValueSource(ints = {10, 120})
    void generateSubmitsFormAndFinishesAfterDisplayingTokens(int speed) throws Exception {
        String prompt = "  First line\nSecond line  ";
        CompletableFuture<GenerateTextInputData> submitted = new CompletableFuture<>();
        GenerateTextViewModel model = new GenerateTextViewModel();
        final GenerateTextPresenter presenter = new GenerateTextPresenter(model);
        GenerateTextView view = onEdt(() -> new GenerateTextView(model));
        GenerateTextController controller = new GenerateTextController(submitted::complete);
        List<String> visibleUpdates = new ArrayList<>();

        final CompletableFuture<String> done = onEdt(() -> {
            view.setGenerateTextController(controller);
            JTextArea output = outputOf(view);
            recordInsertions(output, visibleUpdates);
            final CompletableFuture<String> result = textAtStatus(requireLabel(view, "Idle"),
                    "Done", output);

            ((JTextArea) requireLabel(view, "Prompt").getLabelFor()).setText(prompt);
            field(view, "Maximum new tokens").setText(" 3 ");
            field(view, "Temperature").setText(" 0.75 ");
            field(view, "Write speed (tokens per second)").setText(Integer.toString(speed));
            requireControl(view, JButton.class, "Generate").doClick(0);
            return result;
        });

        GenerateTextInputData request = submitted.get(5, TimeUnit.SECONDS);
        assertEquals(prompt, request.getPrompt());
        assertEquals(3, request.getMaxTokens());
        assertEquals(0.75f, request.getTemperature());

        // Queue all pieces in one Swing event so the timer cannot tick between callbacks.
        SwingUtilities.invokeAndWait(() -> {
            presenter.prepareProgressView("To");
            presenter.prepareProgressView(" be");
            presenter.prepareProgressView("\nagain");
            presenter.prepareSuccessView();

            assertEquals("", outputOf(view).getText());
            requireLabel(view, "Running");

            // Reconnecting during playback must still prevent a second submission.
            view.setGenerateTextController(null);
            assertFalse(requireControl(view, JButton.class, "Stop").isEnabled());
            view.setGenerateTextController(controller);
            assertFalse(requireControl(view, JButton.class, "Generate").isEnabled());
            assertTrue(requireControl(view, JButton.class, "Stop").isEnabled());
        });

        assertEquals("To be\nagain", done.get(5, TimeUnit.SECONDS));
        SwingUtilities.invokeAndWait(() -> {
            List<String> expected = speed == 10
                    ? List.of("To", "To be", "To be\nagain")
                    : List.of("To be", "To be\nagain");
            assertEquals(expected, visibleUpdates);
            assertTrue(requireControl(view, JButton.class, "Generate").isEnabled());
            assertFalse(requireControl(view, JButton.class, "Stop").isEnabled());
        });
    }

    private static void recordInsertions(JTextArea output, List<String> updates) {
        output.getDocument().addDocumentListener(new DocumentListener() {
            @Override
            public void insertUpdate(DocumentEvent event) {
                updates.add(output.getText());
            }

            @Override
            public void removeUpdate(DocumentEvent event) {}

            @Override
            public void changedUpdate(DocumentEvent event) {}
        });
    }

    @Test
    void displayCanCatchUpBeforeWorkerFinishesWithAnEmptyToken() throws Exception {
        GenerateTextViewModel model = new GenerateTextViewModel();
        GenerateTextPresenter presenter = new GenerateTextPresenter(model);
        GenerateTextView view = onEdt(() -> new GenerateTextView(model));
        CompletableFuture<Void> firstVisible = new CompletableFuture<>();

        CompletableFuture<String> done = onEdt(() -> {
            JTextArea output = outputOf(view);
            output.addCaretListener(event -> {
                if ("First".equals(output.getText())) {
                    firstVisible.complete(null);
                }
            });

            final CompletableFuture<String> result = textAtStatus(requireLabel(view, "Idle"),
                    "Done", output);
            view.setGenerateTextController(new GenerateTextController(request -> { }));
            requireControl(view, JButton.class, "Generate").doClick(0);
            presenter.prepareProgressView("First");
            return result;
        });

        firstVisible.get(5, TimeUnit.SECONDS);
        SwingUtilities.invokeAndWait(() -> {
            requireLabel(view, "Running");
            assertEquals("First", outputOf(view).getText());
            presenter.prepareProgressView("");
            presenter.prepareSuccessView();
        });

        assertEquals("First", done.get(5, TimeUnit.SECONDS));
    }

    @ParameterizedTest
    @NullAndEmptySource
    @ValueSource(strings = "Model disconnected.")
    void failurePreservesPartialOutputAndShowsAnErrorOnlyWhenProvided(String message)
            throws Exception {
        SwingUtilities.invokeAndWait(() -> {
            GenerateTextViewModel model = new GenerateTextViewModel();
            GenerateTextPresenter presenter = new GenerateTextPresenter(model);
            GenerateTextView view = new GenerateTextView(model);
            presenter.prepareFailureView("Earlier error");
            final JLabel error = requireLabel(view, "Earlier error");

            presenter.prepareProgressView("Partial");
            presenter.prepareFailureView(message);

            requireLabel(view, "Failed");
            assertEquals("Partial", outputOf(view).getText());
            assertEquals(message, error.getText());
            assertEquals(message != null && !message.isEmpty(), error.getParent().isVisible());
        });
    }

    @Test
    void stoppingBeforeFirstTokenIgnoresEmptyProgressAndLateFailure() throws Exception {
        SwingUtilities.invokeAndWait(() -> {
            GenerateTextViewModel model = new GenerateTextViewModel();
            final GenerateTextPresenter presenter = new GenerateTextPresenter(model);
            GenerateTextView view = new GenerateTextView(model);
            view.setGenerateTextController(new GenerateTextController(request -> { }));

            requireControl(view, JButton.class, "Generate").doClick(0);
            requireControl(view, JButton.class, "Stop").doClick(0);
            presenter.prepareProgressView("");
            requireLabel(view, "Stopping");

            presenter.prepareFailureView("Late failure");
            requireLabel(view, "Stopped");
            assertEquals("", outputOf(view).getText());
            assertTrue(requireControl(view, JButton.class, "Generate").isEnabled());
        });
    }

    @Test
    void savesOnlyTheTextVisibleWhenStopped(@TempDir Path directory) throws Exception {
        Path destination = directory.resolve("continuation.txt");
        CompletableFuture<String> result = new CompletableFuture<>();

        onEdt(() -> {
            GenerateTextViewModel model = new GenerateTextViewModel();
            GenerateTextPresenter presenter = new GenerateTextPresenter(model);
            presenter.prepareProgressView(" First 🌙");

            GenerateTextView view = new GenerateTextView(model) {
                @Override
                ExportDestination chooseOutputFile() {
                    return ExportDestination.newFile(destination);
                }
            };

            model.addExportListener(result::complete);
            ExportTextInteractor export = new ExportTextInteractor(new LocalGeneratedTextWriter(),
                    new ExportTextPresenter(model));
            view.setExportTextController(new ExportTextController(export));
            view.setGenerateTextController(new GenerateTextController(request -> { }));
            presenter.prepareProgressView(" queued");
            presenter.prepareSuccessView();

            requireControl(view, JButton.class, "Stop").doClick(0);
            assertEquals(" First 🌙 queued", model.getState().getGeneratedText());
            requireControl(view, JButton.class, "Save Output").doClick(0);
            return null;
        });

        assertNull(result.get(5, TimeUnit.SECONDS));
        assertEquals(" First 🌙", Files.readString(destination));
    }
}
