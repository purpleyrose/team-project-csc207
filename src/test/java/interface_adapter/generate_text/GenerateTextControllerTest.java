package interface_adapter.generate_text;

import org.junit.jupiter.api.Test;
import use_case.generate_text.GenerateTextInputData;

import java.util.ArrayList;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;

/**
 * Unit tests for {@link GenerateTextController}.
 *
 * <p>A recording input boundary captures each request so the test can check
 * the prompt, token limit, and temperature received by the use case.</p>
 */
class GenerateTextControllerTest {

    @Test
    void forwardsTheExactInputsOnce() {
        List<GenerateTextInputData> receivedRequests = new ArrayList<>();
        GenerateTextController controller = new GenerateTextController(receivedRequests::add);

        String prompt = "  First line\nSecond line  ";
        controller.execute(prompt, 12, 0.75f);

        assertEquals(1, receivedRequests.size());
        GenerateTextInputData request = receivedRequests.get(0);
        assertEquals(prompt, request.getPrompt());
        assertEquals(12, request.getMaxTokens());
        assertEquals(0.75f, request.getTemperature());
    }
}