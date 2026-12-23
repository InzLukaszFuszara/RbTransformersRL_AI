Feature: Basic tutorials
  The reader copies code from the site, runs it with the installed gem and gets the same results.

  Scenario Outline: <tutorial>
    Given I open the tutorial site in English
    When I choose the tutorial "<tutorial>" from the list
    And I add the code of each step to a file and run it, getting the output shown on the page every time
    And I add the solution of the exercise
    Then the program finally prints "<result>"

    Examples:
      | tutorial                          | result                         |
      | Your first training               | sat on the mat. ran home.      |
      | Text as tokens                    | źródło                         |
      | What is inside a model            | 16448                          |
      | Writing text token by token       | 11                             |
      | Random answers                    | true                           |
      | The dataset                       | 7                              |
      | Data from files                   | [:prompt, :completion, :label] |
      | Checking on new data              | true                           |
      | Questions and answers             | false                          |
      | Conversations and the template    | [:messages] Hello!             |
      | A model that chats                | 74                             |
      | Training settings                 | 40                             |
      | The training log                  | 60                             |
      | The learning rate                 | 0.01                           |
      | Saving and loading a model        | 4                              |
      | Resuming training                 | 40                             |
      | Your first preference training    | go away! what now?             |
      | Thumbs up or down                 | hot. true cold. false          |
      | Reward functions                  | [1.0, 0.0, 0.0]                |
      | Your first reinforcement learning | true                           |
