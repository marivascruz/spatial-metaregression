/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,ts,jsx,tsx}'],
  theme: {
    extend: {
      fontFamily: {
        sans: ['Inter', 'system-ui', '-apple-system', 'sans-serif'],
        mono: ['JetBrains Mono', 'ui-monospace', 'SFMono-Regular', 'monospace'],
      },
      colors: {
        obsidian: {
          950: '#060913',
          900: '#0b101d',
          850: '#0f172a',
          800: '#152036',
        },
        axis: {
          int: '#38bdf8',
          lof: '#fb7185',
          am: '#facc15',
          con: '#c084fc',
          sp: '#2dd4bf',
        },
      },
    },
  },
  plugins: [],
}
