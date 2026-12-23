Feature: Intermediate tutorials
  The reader copies code from the site, runs it with the installed gem and gets the same results.

  Scenario Outline: <tutorial>
    Given I open the tutorial site in English
    When I choose the tutorial "<tutorial>" from the list
    And I add the code of each step to a file and run it, getting the output shown on the page every time
    And I add the solution of the exercise
    Then the program finally prints "<result>"

    Examples:
      | tutorial                                | result                                                                                                |
      | LoRA: train a small add-on              | 2048                                                                                                  |
      | Long and short examples                 | 5 5                                                                                                   |
      | DPO without surprises                   | true                                                                                                  |
      | A reward model                          | true                                                                                                  |
      | Several rewards at once                 | normalize_then_sum                                                                                    |
      | RLOO and staying close to the reference | [0.33, -1.0, -1.0, 1.67]                                                                              |
      | Distillation                            | honey. milk.                                                                                          |
      | Preferences without a reference model   | false                                                                                                 |
      | Training from the command line          | books                                                                                                 |
      | Models in the Hugging Face format       | lm_head.weight [20, 32] model.embed_tokens.weight [20, 32] model.layers.0.input_layernorm.weight [32] |
