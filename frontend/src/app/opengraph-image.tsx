import { ImageResponse } from 'next/og';
import index from '../../public/pit-wall/v1/index.json';

export const alt = 'F1 Telemetry Analysis • Miami pit strategy and recorded race replay';
export const size = { width: 1200, height: 630 };
export const contentType = 'image/png';

export default function Image() {
  const racingLine = index.circuits.miami.outline;
  return new ImageResponse(
    <div style={{display:'flex',flexDirection:'column',justifyContent:'space-between',width:'100%',height:'100%',padding:'62px 70px',background:'#0b0c10',color:'#fafafa',borderTop:'10px solid #ef333d'}}>
      <div style={{display:'flex',alignItems:'center',fontSize:32}}>
        <div style={{display:'flex',background:'#cf202b',color:'white',padding:'9px 15px',borderRadius:9,marginRight:16,fontWeight:700}}>F1</div>
        Telemetry Analysis
      </div>
      <div style={{display:'flex',alignItems:'center',justifyContent:'space-between'}}>
        <div style={{display:'flex',flexDirection:'column'}}>
          <div style={{display:'flex',color:'#b5b7be',fontSize:24,letterSpacing:3}}>MIAMI GRAND PRIX</div>
          <div style={{display:'flex',fontWeight:700,letterSpacing:-3,fontSize:77,marginTop:12}}>When would</div>
          <div style={{display:'flex',fontWeight:700,letterSpacing:-3,fontSize:77}}>you pit?</div>
        </div>
        <svg width="530" height="290" viewBox="0 0 160 88" fill="none">
          <polygon stroke="#f1f3f6" strokeWidth="2.4" strokeLinejoin="round" points={racingLine}/>
          <circle cx={racingLine.split(',')[0]} cy={racingLine.split(' ')[0].split(',')[1]} r="3" fill="#ef333d"/>
        </svg>
      </div>
      <div style={{display:'flex',paddingTop:26,borderTop:'1px solid #383940',fontSize:28,color:'#c7cad3'}}>Recorded telemetry  ·  24 simulated circuits  ·  Custom pit strategy</div>
    </div>, size);
}
