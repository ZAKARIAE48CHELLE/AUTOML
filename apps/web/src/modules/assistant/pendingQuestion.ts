import type { ChatMessage } from '@contracts/src'

/** True when the latest assistant message asked the user something: their next message is the answer. */
export const answersQuestion = (messages: ChatMessage[]): boolean => {
  const last = [...messages].sort((a, b) => a.ts.localeCompare(b.ts)).filter((m) => m.role === 'assistant').at(-1)
  return !!last && last.text.trim().slice(-300).includes('?')
}
