import { chromium } from 'playwright-core'
import { existsSync, mkdirSync, readFileSync } from 'node:fs'
import { resolve, join } from 'node:path'
import { pathToFileURL } from 'node:url'

export async function launchChrome(args=[]) {
  const installed=chromium.executablePath().replace(/chromium-\d+\//,'chromium-1248/')
  return chromium.launch({args,headless:true,channel:'chromium',
    executablePath:process.env.SQUISH_CHROME || (existsSync(installed)?installed:undefined)})
}

if (import.meta.main) {
  const fixture=process.argv[2]
  if (!['browser','gpu','speed'].includes(fixture)) throw Error('Unknown test suite')
  const browser=await launchChrome()
  try {
    const page=await browser.newPage()
    page.on('pageerror',e=>console.error(e))
    page.on('console',m=>console.log(m.text()))
    const download=page.waitForEvent('download',{timeout:900000})
    await page.goto(pathToFileURL(resolve('.models',fixture,'index.html')).href)
    const info=await page.evaluate(async()=>{
      const i=(await navigator.gpu?.requestAdapter())?.info
      return [i?.vendor,i?.architecture,i?.isFallbackAdapter]
    })
    console.log(browser.version(),info)
    if(fixture==='browser')await page.getByText('Save browser test report').click()
    const file=await download
    const dest=process.env.SQUISH_BROWSER_REPORTS||'.models/reports/chrome'
    mkdirSync(dest,{recursive:true})
    const output=join(dest,file.suggestedFilename())
    await file.saveAs(output)
    console.log(output)
    const report=JSON.parse(readFileSync(output))
    if(report.error) throw Error(report.error)
  } finally {await browser.close()}
}
