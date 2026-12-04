import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import { normalizeMarkdown } from './markdown'

/** Assistant text (Markdown, possibly flattened on one line by the model) rendered as HTML. */
export function Markdown({ text, className = '' }: { text: string; className?: string }) {
  return (
    <div className={`[&_p]:mb-1.5 last:[&_p]:mb-0 [&_ul]:mb-1.5 [&_ul_ul]:mb-0 [&_ul_ul]:list-[circle] [&_ul]:list-disc [&_ul]:pl-4 [&_ol]:mb-1.5 [&_ol]:list-decimal [&_ol]:pl-4 [&_strong]:font-semibold [&_code]:rounded [&_code]:bg-black/10 [&_code]:px-1 [&_code]:py-0.5 ${className}`}>
      <ReactMarkdown remarkPlugins={[remarkGfm]}>{normalizeMarkdown(text)}</ReactMarkdown>
    </div>
  )
}
