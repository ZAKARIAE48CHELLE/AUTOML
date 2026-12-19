// Contrat E3 — Agentic AI. L'assistant ne lance jamais d'exécution : il crée des versions de workflow (origin = ai) et des PlanProposal.
import type * as C from '@contracts/src'
import { api, get, post, put } from './client'

export const assistantApi = {
  /** Without conversation_id: the user's most recently active conversation in the project. */
  messages: (project_id: string, user_email?: string, conversation_id?: string) => get<C.ChatMessage[]>('/assistant/messages', { project_id, user_email, conversation_id }),
  /** conversation_id continues that conversation; new_conversation starts one; neither continues the latest. */
  send: (project_id: string, message: string, context_refs: string[] = [], user_email?: string, target: { conversation_id?: string; new_conversation?: boolean; client_turn_id?: string } = {}, signal?: AbortSignal) =>
    api<{ user_message: C.ChatMessage; reply: C.ChatMessage; conversation_id?: string }>('POST', '/assistant/messages', { body: { project_id, message, context_refs, user_email, ...target }, signal }),
  /** Stops a running turn (sent with client_turn_id): generation is interrupted and nothing is saved. */
  cancelTurn: (client_turn_id: string) => post<{ status: string }>(`/assistant/turns/${client_turn_id}/cancel`),
  /** q: keeps conversations whose title or messages contain it (case- and accent-insensitive). */
  conversations: (user_email: string, project_id?: string, q?: string) => get<C.ConversationSummary[]>('/assistant/conversations', { user_email, project_id, q }),
  renameConversation: (id: string, user_email: string, title: string) => api<C.ConversationSummary>('PUT', `/assistant/conversations/${id}/title`, { query: { user_email }, body: { title } }),
  conversation: (id: string, user_email: string) => get<C.ConversationSummary & { messages: C.ChatMessage[] }>(`/assistant/conversations/${id}`, { user_email }),
  deleteConversation: (id: string, user_email: string) => api<void>('DELETE', `/assistant/conversations/${id}`, { query: { user_email } }),
  parseGoal: (text: string, dataset_version_id: string) => post<{ goal: C.GoalSpec; questions: string[]; warnings: string[]; simulated?: boolean }>('/assistant/goals/parse', { text, dataset_version_id }),
  propose: (goal_id: string, dataset_version_id: string) => post<C.PlanProposal>('/assistant/proposals', { goal_id, dataset_version_id }),
  proposal: (id: string) => get<C.PlanProposal>(`/assistant/proposals/${id}`),
  explain: (subject_ref: string, project_id: string) => post<C.Explanation>('/assistant/explanations', { subject_ref, project_id }),
  mode: (project_id: string) => get<{ project_id: string; mode: C.Mode }>('/assistant/mode', { project_id }),
  setMode: (project_id: string, mode: C.Mode) => put<{ project_id: string; mode: C.Mode }>('/assistant/mode', { project_id, mode }),
  audit: (project_id: string, f: { action?: string; actor_type?: string; source?: string } = {}) => get<C.AuditEvent[]>('/assistant/audit', { project_id, ...f }),
  policy: () => get<{ classes: { id: C.OpClass; label: string; examples: string }[]; modes: string[]; matrix: { cls: C.OpClass; auto: string; guided: string; expert: string }[] }>('/policy/matrix'),
}
