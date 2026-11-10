const fs=require('fs'),path=require('path'),sharp=require('sharp');
const dir=path.resolve(process.argv[2]||path.join(__dirname,'generated'));
(async()=>{for(const f of fs.readdirSync(dir).filter(x=>x.endsWith('.svg'))){await sharp(path.join(dir,f)).png().toFile(path.join(dir,f.replace(/\.svg$/,'.png')))}console.log('Rendered SVG files in '+dir)})();
