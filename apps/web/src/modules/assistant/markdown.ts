// LLM answers often arrive on a single line ("… : * **A** : x * **B** : y"); markdown needs line breaks to build lists.
const TRAILING_HEADING = /\s*(\*\*[^*]+:\s*\*\*)\s*$/ // "… complètes. **Statistiques clés :**"

const BR = /<br\s*\/?>/gi

// A raw <br> from the model: a space inside a table row (a line break would end the row), else a line break.
// Code blocks and inline code are left as they are.
export function replaceBr(text: string): string {
  return text.split(/(```[\s\S]*?(?:```|$)|`[^`\n]*`)/).map((part, i) => i % 2 ? part
    : part.split('\n').map((line) => line.replace(BR, /^\s*\|/.test(line) ? ' ' : '\n')).join('\n')).join('')
}

export function normalizeMarkdown(raw: string): string {
  const text = replaceBr(raw)
  if (text.includes('\n')) return text
  const [intro, ...items] = text.split(/\s+[*•]\s+(?=\S)/)
  if (!items.length) return text
  const out: string[] = []
  const pushText = (s: string, bullet: boolean, indent: boolean) => {
    const m = s.match(TRAILING_HEADING)
    const body = m ? s.slice(0, m.index).trim() : s.trim()
    if (body) out.push(bullet ? `${indent ? '  ' : ''}- ${body}` : body)
    if (m) out.push('', m[1], '')
    return !!m
  }
  pushText(intro, false, false)
  out.push('')
  let nested = false
  for (const item of items) {
    if (/^\*\*/.test(item)) nested = false
    const endedWithHeading = pushText(item, true, nested)
    if (endedWithHeading) nested = false
    else if (/:\s*$/.test(item)) nested = true
  }
  return out.join('\n').replace(/\n{3,}/g, '\n\n').trim()
}
