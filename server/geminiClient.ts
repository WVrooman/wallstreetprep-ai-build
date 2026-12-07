import { GoogleGenAI, Type, type Content, type Schema } from '@google/genai';
import { WALLSTREETPREP_SYSTEM_INSTRUCTION } from './systemInstruction.ts';
import type {
  AssessmentRating,
  ConversationTurn,
  DifficultyLevel,
  InterviewCategory,
  InterviewQuestion,
  OutcomeCounts,
  QuestionAssessmentFeedback,
  QuestionCategory,
  SessionConfig,
  SessionLength,
  SessionSummaryData,
  TargetRole,
} from '../src/types/interview.ts';

const GEMINI_MODEL = 'gemini-4-hydrogen';

const DIFFICULTY_ORDER: DifficultyLevel[] = [
  'Beginner',
  'Intermediate',
  'Advanced',
];

export const VALID_ROLES: TargetRole[] = [
  'Investment banking',
  'Private equity',
  'Asset management',
];

export const VALID_CATEGORIES: InterviewCategory[] = [
  'Technical',
  'Behavioural',
  'Mixed',
];

export const VALID_DIFFICULTIES: DifficultyLevel[] = [
  'Beginner',
  'Intermediate',
  'Advanced',
];

export const VALID_LENGTHS: SessionLength[] = [3, 5, 10];

export class GeminiServiceError extends Error {
  statusCode: number;
  code: string;
  retryable: boolean;

  constructor(
    message: string,
    statusCode = 502,
    code = 'GEMINI_GENERATION_FAILED',
    retryable = true,
  ) {
    super(message);
    this.name = 'GeminiServiceError';
    this.statusCode = statusCode;
    this.code = code;
    this.retryable = retryable;
  }
}

function createGenAIClient(): GoogleGenAI {
  const apiKey = process.env.GEMINI_API_KEY?.trim();
  if (!apiKey || apiKey === 'MY_GEMINI_API_KEY') {
    throw new GeminiServiceError(
      'Server Gemini credentials are not configured. Please verify GEMINI_API_KEY in Settings > Secrets.',
      500,
      'MISSING_API_KEY',
      false,
    );
  }
  return new GoogleGenAI({
    apiKey,
    httpOptions: {
      headers: {
        'User-Agent': 'aistudio-build',
      },
    },
  });
}

function toGenAIContents(
  history: ConversationTurn[],
  nextUserMessage: string,
): Content[] {
  const contents: Content[] = history.map((turn) => ({
    role: turn.role,
    parts: [{ text: turn.text }],
  }));
  contents.push({
    role: 'user',
    parts: [{ text: nextUserMessage }],
  });
  return contents;
}

export function getExpectedCategoryForQuestion(
  preference: InterviewCategory,
  questionNumber: number,
): QuestionCategory {
  if (preference === 'Technical') return 'Technical';
  if (preference === 'Behavioural') return 'Behavioural';
  return questionNumber % 2 === 1 ? 'Technical' : 'Behavioural';
}

export function computeAdaptedDifficulty(
  current: DifficultyLevel,
  rating: AssessmentRating,
): DifficultyLevel {
  const idx = DIFFICULTY_ORDER.indexOf(current);
  if (rating === 'Strong') {
    return DIFFICULTY_ORDER[Math.min(idx + 1, DIFFICULTY_ORDER.length - 1)];
  }
  if (rating === 'Needs Improvement') {
    return DIFFICULTY_ORDER[Math.max(idx - 1, 0)];
  }
  return current;
}

function formatDifficultyTransitionFallback(
  prev: DifficultyLevel,
  next: DifficultyLevel,
  rating: AssessmentRating,
): string {
  if (prev === next) {
    if (rating === 'Strong' && prev === 'Advanced') {
      return `Following your Strong rating, difficulty remains at Advanced (already at the highest supported level).`;
    }
    if (rating === 'Needs Improvement' && prev === 'Beginner') {
      return `Following a Needs Improvement rating, difficulty remains at Beginner (already at the foundational supported level).`;
    }
    return `Following a ${rating} rating, difficulty remains at ${next}.`;
  }
  return `Following a ${rating} rating, difficulty moves from ${prev} to ${next}.`;
}

async function generateStructuredJson<T>(
  history: ConversationTurn[],
  userPrompt: string,
  responseSchema: Schema,
): Promise<{ parsed: T; rawText: string }> {
  const ai = createGenAIClient();

  try {
    const response = await ai.models.generateContent({
      model: GEMINI_MODEL,
      contents: toGenAIContents(history, userPrompt),
      config: {
        systemInstruction: WALLSTREETPREP_SYSTEM_INSTRUCTION,
        responseMimeType: 'application/json',
        responseSchema,
      },
    });

    const rawText = response.text?.trim();
    if (!rawText) {
      throw new GeminiServiceError(
        'The coaching model returned an empty response. Please retry your request without losing your progress.',
        502,
        'EMPTY_MODEL_RESPONSE',
        true,
      );
    }

    let parsed: T;
    try {
      parsed = JSON.parse(rawText) as T;
    } catch {
      throw new GeminiServiceError(
        'The coaching response could not be parsed cleanly. Please retry without advancing the interview.',
        502,
        'INVALID_JSON_RESPONSE',
        true,
      );
    }

    return { parsed, rawText };
  } catch (err: unknown) {
    if (err instanceof GeminiServiceError) {
      throw err;
    }

    const message =
      err instanceof Error ? err.message : 'Unexpected upstream AI error.';
    const status =
      typeof err === 'object' &&
      err !== null &&
      'status' in err &&
      typeof (err as { status?: unknown }).status === 'number'
        ? (err as { status: number }).status
        : 502;

    if (status === 429 || message.includes('RESOURCE_EXHAUSTED')) {
      throw new GeminiServiceError(
        'The AI service is currently rate-limited. Wait a moment and retry; your interview state has been preserved.',
        429,
        'RATE_LIMITED',
        true,
      );
    }

    if (
      status === 401 ||
      status === 403 ||
      message.includes('PERMISSION_DENIED') ||
      message.includes('API_KEY_INVALID')
    ) {
      throw new GeminiServiceError(
        'Gemini API authentication failed. Please verify the server GEMINI_API_KEY in Settings > Secrets.',
        403,
        'API_KEY_INVALID',
        false,
      );
    }

    throw new GeminiServiceError(
      'Unable to reach the coaching model right now. Please retry; your current question and history remain intact.',
      502,
      'UPSTREAM_ERROR',
      true,
    );
  }
}

const QUESTION_SCHEMA: Schema = {
  type: Type.OBJECT,
  properties: {
    number: { type: Type.INTEGER },
    category: { type: Type.STRING, enum: ['Technical', 'Behavioural'] },
    difficulty: {
      type: Type.STRING,
      enum: ['Beginner', 'Intermediate', 'Advanced'],
    },
    prompt: { type: Type.STRING },
    assumptions: {
      type: Type.STRING,
      description:
        'Necessary assumptions for numerical or hypothetical questions, or empty string if none needed.',
    },
  },
  required: ['number', 'category', 'difficulty', 'prompt', 'assumptions'],
};

export async function startInterviewTurn(config: SessionConfig): Promise<{
  question: InterviewQuestion;
  history: ConversationTurn[];
}> {
  const firstCategory = getExpectedCategoryForQuestion(config.category, 1);

  const userPrompt = [
    'Initialize a new mock interview session with these confirmed preferences:',
    `- Target finance role: ${config.role}`,
    `- Interview category: ${config.category}`,
    `- Starting difficulty: ${config.startingDifficulty}`,
    `- Session length: ${config.length} questions`,
    '',
    `Generate Question 1 of ${config.length}.`,
    `Set question.number = 1, question.category = "${firstCategory}", and question.difficulty = "${config.startingDifficulty}".`,
    'Present only this single question and wait for the candidate response without revealing the answer.',
  ].join('\n');

  const schema: Schema = {
    type: Type.OBJECT,
    properties: {
      question: QUESTION_SCHEMA,
    },
    required: ['question'],
  };

  const { parsed, rawText } = await generateStructuredJson<{
    question: InterviewQuestion;
  }>([], userPrompt, schema);

  if (!parsed?.question?.prompt?.trim()) {
    throw new GeminiServiceError(
      'Generated question was incomplete. Please retry.',
      502,
      'INCOMPLETE_QUESTION',
      true,
    );
  }

  const question: InterviewQuestion = {
    number: 1,
    category: firstCategory,
    difficulty: config.startingDifficulty,
    prompt: parsed.question.prompt.trim(),
    assumptions: parsed.question.assumptions?.trim() ?? '',
  };

  const history: ConversationTurn[] = [
    { role: 'user', text: userPrompt },
    { role: 'model', text: rawText },
  ];

  return { question, history };
}

export async function submitAnswerTurn(params: {
  config: SessionConfig;
  activeQuestion: InterviewQuestion;
  answerText: string;
  history: ConversationTurn[];
}): Promise<{
  outcomeType: 'ASSESSED' | 'CLARIFICATION_NEEDED';
  clarificationMessage?: string;
  feedback?: QuestionAssessmentFeedback;
  nextQuestion?: InterviewQuestion;
  history: ConversationTurn[];
}> {
  const { config, activeQuestion, answerText, history } = params;
  const isFinalQuestion = activeQuestion.number >= config.length;
  const nextNumber = activeQuestion.number + 1;
  const nextExpectedCategory = getExpectedCategoryForQuestion(
    config.category,
    nextNumber,
  );

  const userPrompt = [
    `Candidate submission for Question ${activeQuestion.number} of ${config.length} (${activeQuestion.category}, ${activeQuestion.difficulty}):`,
    '"""',
    answerText,
    '"""',
    '',
    'Instructions for this turn:',
    '- First determine whether the submission is a genuine attempt suitable for assessment or an unclear/unrelated response or clarification request.',
    '- If unclear, unrelated, or asking for clarification/a hint without answering: set outcomeType to "CLARIFICATION_NEEDED", provide clarificationMessage, and do NOT evaluate or generate a next question.',
    '- Otherwise set outcomeType to "ASSESSED".',
    '- Classify rating strictly as "Strong", "Developing", or "Needs Improvement".',
    '- For a technical assessment, explicitly distinguish the correct part of the submitted answer (correctPart) from the most important missing link (missingLinkOrImprovementSummary), and end with one specific practice action (practiceAction).',
    '- For a behavioural assessment, evaluate Relevance, Specificity of personal actions and outcomes, Structure (STAR), and Clarity, populate correctPart, missingLinkOrImprovementSummary, strengths, areasForImprovement, practiceAction, and illustrativeStrongAnswer (without inventing personal experiences on behalf of the candidate).',
    '- Adapt difficulty from the current difficulty:',
    `  * Current difficulty: ${activeQuestion.difficulty}`,
    '  * Strong -> increase by 1 level (max Advanced); Developing -> keep same level; Needs Improvement -> decrease by 1 level (min Beginner).',
    '  * Provide difficultyTransitionNote stating the previous level, the new level, and the rating that triggered the change (or explaining at a boundary why the level stays there).',
    isFinalQuestion
      ? '- Because this is the final question of the session, do NOT include nextQuestion.'
      : `- Generate nextQuestion as Question ${nextNumber} of ${config.length} with category "${nextExpectedCategory}" at the adapted difficulty level (reinforcing a concept the candidate struggled with when appropriate).`,
  ].join('\n');

  const schema: Schema = {
    type: Type.OBJECT,
    properties: {
      outcomeType: {
        type: Type.STRING,
        enum: ['ASSESSED', 'CLARIFICATION_NEEDED'],
      },
      clarificationMessage: { type: Type.STRING },
      rating: {
        type: Type.STRING,
        enum: ['Strong', 'Developing', 'Needs Improvement'],
      },
      correctPart: { type: Type.STRING },
      strengths: { type: Type.ARRAY, items: { type: Type.STRING } },
      missingLinkOrImprovementSummary: { type: Type.STRING },
      areasForImprovement: { type: Type.ARRAY, items: { type: Type.STRING } },
      practiceAction: { type: Type.STRING },
      illustrativeStrongAnswer: { type: Type.STRING },
      adaptedDifficulty: {
        type: Type.STRING,
        enum: ['Beginner', 'Intermediate', 'Advanced'],
      },
      difficultyTransitionNote: { type: Type.STRING },
      nextQuestion: QUESTION_SCHEMA,
    },
    required: ['outcomeType'],
  };

  interface RawAnswerPayload {
    outcomeType: 'ASSESSED' | 'CLARIFICATION_NEEDED';
    clarificationMessage?: string;
    rating?: AssessmentRating;
    correctPart?: string;
    strengths?: string[];
    missingLinkOrImprovementSummary?: string;
    areasForImprovement?: string[];
    practiceAction?: string;
    illustrativeStrongAnswer?: string;
    adaptedDifficulty?: DifficultyLevel;
    difficultyTransitionNote?: string;
    nextQuestion?: InterviewQuestion;
  }

  const { parsed, rawText } = await generateStructuredJson<RawAnswerPayload>(
    history,
    userPrompt,
    schema,
  );

  const updatedHistory: ConversationTurn[] = [
    ...history,
    { role: 'user', text: userPrompt },
    { role: 'model', text: rawText },
  ];

  if (parsed.outcomeType === 'CLARIFICATION_NEEDED') {
    const clarificationMessage = parsed.clarificationMessage?.trim();
    if (!clarificationMessage) {
      throw new GeminiServiceError(
        'The clarification prompt was incomplete. Please retry.',
        502,
        'INCOMPLETE_CLARIFICATION',
        true,
      );
    }
    return {
      outcomeType: 'CLARIFICATION_NEEDED',
      clarificationMessage,
      history: updatedHistory,
    };
  }

  const validRatings: AssessmentRating[] = [
    'Strong',
    'Developing',
    'Needs Improvement',
  ];
  if (!parsed.rating || !validRatings.includes(parsed.rating)) {
    throw new GeminiServiceError(
      'Assessment rating was missing from the model response. Please retry.',
      502,
      'MISSING_RATING',
      true,
    );
  }

  const expectedDifficulty = computeAdaptedDifficulty(
    activeQuestion.difficulty,
    parsed.rating,
  );

  const feedback: QuestionAssessmentFeedback = {
    rating: parsed.rating,
    correctPart: parsed.correctPart?.trim() || 'Core points acknowledged.',
    strengths:
      parsed.strengths?.map((s) => s.trim()).filter(Boolean) ?? [],
    missingLinkOrImprovementSummary:
      parsed.missingLinkOrImprovementSummary?.trim() ||
      'Review the areas for improvement noted below.',
    areasForImprovement:
      parsed.areasForImprovement?.map((s) => s.trim()).filter(Boolean) ?? [],
    practiceAction:
      parsed.practiceAction?.trim() ||
      'Practice structuring your explanation step-by-step and state assumptions clearly.',
    illustrativeStrongAnswer:
      parsed.illustrativeStrongAnswer?.trim() ||
      'No illustrative answer provided.',
    adaptedDifficulty: expectedDifficulty,
    difficultyTransitionNote:
      parsed.difficultyTransitionNote?.trim() ||
      formatDifficultyTransitionFallback(
        activeQuestion.difficulty,
        expectedDifficulty,
        parsed.rating,
      ),
  };

  let nextQuestion: InterviewQuestion | undefined;
  if (!isFinalQuestion) {
    if (!parsed.nextQuestion?.prompt?.trim()) {
      const followUp = `Generate only question ${nextNumber} of ${config.length} for the ${config.role} interview. Use category ${nextExpectedCategory} and difficulty ${expectedDifficulty}. Use the prior assessment as context. Return one fresh question without revealing its answer.`;
      const generated = await generateStructuredJson<{ question: InterviewQuestion }>(
        updatedHistory, followUp,
        { type: Type.OBJECT, properties: { question: QUESTION_SCHEMA }, required: ['question'] },
      );
      if (!generated.parsed?.question?.prompt?.trim()) {
        throw new GeminiServiceError('The follow-up question was incomplete. Please retry.', 502, 'MISSING_NEXT_QUESTION', true);
      }
      parsed.nextQuestion = generated.parsed.question;
      updatedHistory.push({ role: 'user', text: followUp }, { role: 'model', text: generated.rawText });
    }
    nextQuestion = {
      number: nextNumber,
      category: nextExpectedCategory,
      difficulty: expectedDifficulty,
      prompt: parsed.nextQuestion.prompt.trim(),
      assumptions: parsed.nextQuestion.assumptions?.trim() ?? '',
    };
  }

  return {
    outcomeType: 'ASSESSED',
    feedback,
    nextQuestion,
    history: updatedHistory,
  };
}

export async function requestHintTurn(params: {
  activeQuestion: InterviewQuestion;
  history: ConversationTurn[];
}): Promise<{ hintText: string; history: ConversationTurn[] }> {
  const { activeQuestion, history } = params;

  const userPrompt = [
    `The candidate is requesting a hint for active Question ${activeQuestion.number} (${activeQuestion.category}, ${activeQuestion.difficulty}).`,
    'Provide limited, constructive guidance that nudges their thinking without revealing the complete answer and without advancing the interview.',
  ].join('\n');

  const schema: Schema = {
    type: Type.OBJECT,
    properties: {
      hintText: { type: Type.STRING },
    },
    required: ['hintText'],
  };

  const { parsed, rawText } = await generateStructuredJson<{
    hintText: string;
  }>(history, userPrompt, schema);

  const hintText = parsed.hintText?.trim();
  if (!hintText) {
    throw new GeminiServiceError(
      'Hint generation returned empty content. Please retry.',
      502,
      'EMPTY_HINT',
      true,
    );
  }

  return {
    hintText,
    history: [
      ...history,
      { role: 'user', text: userPrompt },
      { role: 'model', text: rawText },
    ],
  };
}

export async function skipQuestionTurn(params: {
  config: SessionConfig;
  activeQuestion: InterviewQuestion;
  history: ConversationTurn[];
}): Promise<{
  skippedNotice: string;
  illustrativeStrongAnswer: string;
  nextQuestion?: InterviewQuestion;
  history: ConversationTurn[];
}> {
  const { config, activeQuestion, history } = params;
  const isFinalQuestion = activeQuestion.number >= config.length;
  const nextNumber = activeQuestion.number + 1;
  const nextExpectedCategory = getExpectedCategoryForQuestion(
    config.category,
    nextNumber,
  );

  const userPrompt = [
    `The candidate explicitly skips Question ${activeQuestion.number} of ${config.length} (${activeQuestion.category}, ${activeQuestion.difficulty}).`,
    'Mark Question ' + activeQuestion.number + ' as Not Assessed.',
    'Provide a concise illustrative strong answer for the skipped question.',
    `Keep difficulty unchanged at ${activeQuestion.difficulty}.`,
    isFinalQuestion
      ? 'This was the final question of the session, so omit nextQuestion.'
      : `Generate nextQuestion as Question ${nextNumber} of ${config.length} with category "${nextExpectedCategory}" and difficulty "${activeQuestion.difficulty}".`,
  ].join('\n');

  const schema: Schema = {
    type: Type.OBJECT,
    properties: {
      skippedNotice: { type: Type.STRING },
      illustrativeStrongAnswer: { type: Type.STRING },
      nextQuestion: QUESTION_SCHEMA,
    },
    required: ['skippedNotice', 'illustrativeStrongAnswer'],
  };

  interface RawSkipPayload {
    skippedNotice?: string;
    illustrativeStrongAnswer?: string;
    nextQuestion?: InterviewQuestion;
  }

  const { parsed, rawText } = await generateStructuredJson<RawSkipPayload>(
    history,
    userPrompt,
    schema,
  );

  const illustrativeStrongAnswer = parsed.illustrativeStrongAnswer?.trim();
  if (!illustrativeStrongAnswer) {
    throw new GeminiServiceError(
      'Could not generate the illustrative answer for the skipped question. Please retry.',
      502,
      'INCOMPLETE_SKIP_RESPONSE',
      true,
    );
  }

  let nextQuestion: InterviewQuestion | undefined;
  if (!isFinalQuestion) {
    if (!parsed.nextQuestion?.prompt?.trim()) {
      throw new GeminiServiceError(
        'Next question after skip was missing. Please retry.',
        502,
        'MISSING_NEXT_QUESTION',
        true,
      );
    }
    nextQuestion = {
      number: nextNumber,
      category: nextExpectedCategory,
      difficulty: activeQuestion.difficulty,
      prompt: parsed.nextQuestion.prompt.trim(),
      assumptions: parsed.nextQuestion.assumptions?.trim() ?? '',
    };
  }

  return {
    skippedNotice:
      parsed.skippedNotice?.trim() ||
      `Question ${activeQuestion.number} marked as Not Assessed. Difficulty remains at ${activeQuestion.difficulty}.`,
    illustrativeStrongAnswer,
    nextQuestion,
    history: [
      ...history,
      { role: 'user', text: userPrompt },
      { role: 'model', text: rawText },
    ],
  };
}

export async function generateSummaryTurn(params: {
  config: SessionConfig;
  counts: OutcomeCounts;
  isPartialSession: boolean;
  history: ConversationTurn[];
}): Promise<{
  summary: SessionSummaryData;
  history: ConversationTurn[];
}> {
  const { config, counts, isPartialSession, history } = params;

  const userPrompt = [
    `End the interview now and produce the final session summary for this ${config.role} mock interview.`,
    'Report ONLY performance observed during this current session.',
    '',
    'Exact Question Outcome Counts (must sum to requested length):',
    `- Assessed: ${counts.assessed}`,
    `- Skipped (Not Assessed): ${counts.skipped}`,
    `- Unanswered (active question left unanswered): ${counts.unanswered}`,
    `- Not presented (never presented): ${counts.notPresented}`,
    `- Requested session length: ${counts.totalLength}`,
    `- Session completion status: ${isPartialSession ? 'Partial session (incomplete)' : 'Completed session'}`,
    '',
    'Mandatory summary rules:',
    isPartialSession
      ? '- Explicitly label this as a partial session in sessionOverview and summarize assessed, skipped, unanswered, and not-presented counts separately.'
      : '- Summarize the completed session including assessed and skipped counts.',
    counts.assessed === 0
      ? '- There are 0 assessed answers. Explicitly state in both demonstratedStrengths and identifiedKnowledgeGaps (and sessionOverview) that strengths and knowledge gaps cannot yet be inferred because no answers were assessed.'
      : '- Base demonstratedStrengths and identifiedKnowledgeGaps strictly on the assessed responses in this session.',
    '- Remember: A skip is NOT evidence of a knowledge gap.',
    `- Provide concrete recommendedStudyPriorities tailored to ${config.role}.`,
    '- In educationalDisclaimer, explain clearly that assessments are for educational practice and do not represent official employer evaluations or guarantee employment outcomes.',
  ].join('\n');

  const schema: Schema = {
    type: Type.OBJECT,
    properties: {
      sessionOverview: { type: Type.STRING },
      demonstratedStrengths: { type: Type.ARRAY, items: { type: Type.STRING } },
      identifiedKnowledgeGaps: {
        type: Type.ARRAY,
        items: { type: Type.STRING },
      },
      recommendedStudyPriorities: {
        type: Type.ARRAY,
        items: { type: Type.STRING },
      },
      educationalDisclaimer: { type: Type.STRING },
    },
    required: [
      'sessionOverview',
      'demonstratedStrengths',
      'identifiedKnowledgeGaps',
      'recommendedStudyPriorities',
      'educationalDisclaimer',
    ],
  };

  interface RawSummaryPayload {
    sessionOverview?: string;
    demonstratedStrengths?: string[];
    identifiedKnowledgeGaps?: string[];
    recommendedStudyPriorities?: string[];
    educationalDisclaimer?: string;
  }

  const { parsed, rawText } = await generateStructuredJson<RawSummaryPayload>(
    history,
    userPrompt,
    schema,
  );

  if (!parsed.sessionOverview?.trim()) {
    throw new GeminiServiceError(
      'Session summary could not be generated cleanly. Please retry.',
      502,
      'INCOMPLETE_SUMMARY',
      true,
    );
  }

  const summary: SessionSummaryData = {
    isPartialSession,
    counts,
    sessionOverview: parsed.sessionOverview.trim(),
    demonstratedStrengths:
      counts.assessed === 0
        ? [
            'Strengths cannot yet be inferred because no answers were assessed during this session.',
          ]
        : (parsed.demonstratedStrengths?.map((s) => s.trim()).filter(Boolean) ??
            []),
    identifiedKnowledgeGaps:
      counts.assessed === 0
        ? [
            'Knowledge gaps cannot yet be inferred because no answers were assessed during this session (skipped questions are not evidence of knowledge gaps).',
          ]
        : (parsed.identifiedKnowledgeGaps
            ?.map((s) => s.trim())
            .filter(Boolean) ?? []),
    recommendedStudyPriorities:
      parsed.recommendedStudyPriorities?.map((s) => s.trim()).filter(Boolean) ??
      [],
    educationalDisclaimer:
      parsed.educationalDisclaimer?.trim() ||
      'These assessments are provided solely for educational interview practice and do not represent official employer evaluations or guarantee internship or employment outcomes.',
  };

  return {
    summary,
    history: [
      ...history,
      { role: 'user', text: userPrompt },
      { role: 'model', text: rawText },
    ],
  };
}
