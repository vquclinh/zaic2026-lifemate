-- Turn the Markdown into print-ready LaTeX:
--  * mermaid blocks -> TikZ figures (in order)
--  * other code blocks -> Verbatim in a light box, box-drawing characters made ASCII
local figs = {
  {file = "fig_architecture.tex", caption = "Architecture for one sample, from audio to the submission line. Only calls accepted by the guard layer reach \\texttt{env.call}, where every call is logged and scored."},
  {file = "fig_data_engine.tex", caption = "Data engine in nine steps. Steps 2, 6 and 8 are filters."},
  {file = "fig_training.tex", caption = "Training pipeline."},
}
local n = 0

local function ascii_tree(s)
  s = s:gsub("├── ", "|-- "):gsub("└── ", "`-- "):gsub("│   ", "|   "):gsub("│", "|")
  return s
end

function CodeBlock(el)
  if el.classes:includes("mermaid") then
    n = n + 1
    local f = figs[n]
    return pandoc.RawBlock("latex",
      "\\begin{figure}[H]\n\\centering\n\\input{" .. f.file .. "}\n\\caption{" .. f.caption .. "}\n\\end{figure}")
  end
  local text = ascii_tree(el.text)
  return pandoc.RawBlock("latex",
    "\\begin{codebox}\n\\begin{Verbatim}[breaklines,breakanywhere=false,fontsize=\\footnotesize]\n" ..
    text .. "\n\\end{Verbatim}\n\\end{codebox}")
end
